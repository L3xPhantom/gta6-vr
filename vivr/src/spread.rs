//! 0.9.189 (`no_spread`): the player's bullets go exactly where the gun in the hand points (Axel).
//!
//! The game's function that readies one bullet (game+0x2528830) first keeps where the shot goes and
//! then moves that place at random, by the gun's accuracy, how long it has been firing and who
//! fires; it runs once for every pellet of a shotgun. In VR the hand itself is the aim, and the
//! line is already the gun's (pose.rs, `vector_detour`): after the game's function, for the player,
//! the place it kept is put back. Where the bullet leaves from is not touched.

use alloc::string::String;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use viper_rt::engine::{plausible, rd};

use crate::relay::{Moved, Relay};

const READY_RVA: u32 = 0x0252_8830;
/// push r15, r14, r13, r12, rsi, rdi, rbp, rbx; sub rsp, 0x358.
const READY_CODE: [u8; 19] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x58,
    0x03, 0x00, 0x00,
];
static READY: Relay = Relay::new(
    READY_RVA,
    &READY_CODE,
    Moved::AsIs,
    u64::from_le_bytes(*b"VRSPRD1\0"),
);

/// In the shot's record: who fires, how many pellets, where the shot leaves from, where it goes
/// as aimed and where it goes in the end (four floats each).
const BY: usize = 0x50;
const PELLETS: usize = 0xDC;
const FROM: usize = 0x110;
const AIMED: usize = 0x140;
const GOES: usize = 0x150;

/// The game's own spread; none but between a shotgun's pellets; none.
pub const GAMES: u32 = 0;
pub const PELLETS_ONLY: u32 = 1;
pub const NONE: u32 = 2;

static MODE: AtomicU32 = AtomicU32::new(NONE);
static LIVE_US: AtomicU64 = AtomicU64::new(0);
static N: AtomicU32 = AtomicU32::new(0);
static PUT_BACK: AtomicU32 = AtomicU32::new(0);
/// The most the game moved one since the last note (thousandths of a degree).
static MOST: AtomicU32 = AtomicU32::new(0);

pub fn set_mode(mode: u32) {
    MODE.store(mode.min(NONE), Ordering::Relaxed);
}

/// VR has the view now (us).
pub fn live(now_us: u64) {
    LIVE_US.store(now_us, Ordering::Relaxed);
}

pub fn is_live() -> bool {
    viper_rt::sys::now_us().saturating_sub(LIVE_US.load(Ordering::Relaxed)) < 300_000
}

fn straight(mode: u32, pellets: u8) -> bool {
    mode == NONE || mode == PELLETS_ONLY && pellets <= 1
}

/// How far apart two places are as seen from a third (degrees); `None`: not three real places.
fn apart(from: [f32; 3], a: [f32; 3], b: [f32; 3]) -> Option<f32> {
    let to = |p: [f32; 3]| [p[0] - from[0], p[1] - from[1], p[2] - from[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (a, b) = (to(a), to(b));
    let len = libm::sqrtf(dot(a, a) * dot(b, b));
    if !len.is_finite() || len < 1.0e-4 {
        return None;
    }
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    // (Small angles: by the distance across, the cosine has no digits left there.)
    let across = libm::sqrtf(dot(d, d) / len);
    Some((2.0 * libm::asinf((across * 0.5).min(1.0))).to_degrees())
}

unsafe extern "system" fn ready_detour(weapon: usize, shot: usize) -> usize {
    let original = READY.original();
    if original == 0 {
        return 0;
    }
    let f: unsafe extern "system" fn(usize, usize) -> usize = core::mem::transmute(original);
    let out = f(weapon, shot);
    let mode = MODE.load(Ordering::Relaxed);
    if mode == GAMES || !plausible(shot) || !is_live() {
        return out;
    }
    let player = viper_rt::engine::local_ped();
    if player == 0 || rd::<usize>(shot + BY) != player {
        return out;
    }
    N.fetch_add(1, Ordering::Relaxed);
    if !straight(mode, rd::<u8>(shot + PELLETS)) {
        return out;
    }
    let aimed = rd::<[f32; 4]>(shot + AIMED);
    let goes = rd::<[f32; 4]>(shot + GOES);
    let v = |p: [f32; 4]| [p[0], p[1], p[2]];
    if let Some(deg) = apart(v(rd::<[f32; 4]>(shot + FROM)), v(aimed), v(goes)) {
        MOST.fetch_max((deg * 1000.0) as u32, Ordering::Relaxed);
        core::ptr::write_volatile((shot + GOES) as *mut [f32; 4], aimed);
        PUT_BACK.fetch_add(1, Ordering::Relaxed);
    }
    out
}

/// Puts the detour in (home thread). The text says how it went.
///
/// # Safety
/// Patches the game's code the first time.
pub unsafe fn start() -> String {
    match READY.install(ready_detour as *const () as usize) {
        Ok(how) => String::from(how),
        Err(e) => alloc::format!("NOT in: {e}"),
    }
}

pub fn unload() {
    READY.release();
}

/// For the log.
pub fn note() -> String {
    alloc::format!(
        " | bullets (no_spread {}): {} of the player's, {} put back on the gun's line; the game had moved one by up to {:.2} deg",
        MODE.load(Ordering::Relaxed),
        N.load(Ordering::Relaxed),
        PUT_BACK.load(Ordering::Relaxed),
        MOST.swap(0, Ordering::Relaxed) as f32 / 1000.0
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shotgun_may_keep_its_pellets_apart() {
        assert!(straight(NONE, 1) && straight(NONE, 9));
        assert!(straight(PELLETS_ONLY, 1) && !straight(PELLETS_ONLY, 9));
        assert!(!straight(GAMES, 1));
    }

    #[test]
    fn the_spread_is_told_in_degrees() {
        let o = [0.0; 3];
        let d = apart(o, [100.0, 0.0, 0.0], [100.0, 1.7455, 0.0]).unwrap();
        assert!((d - 1.0).abs() < 0.01, "{d}");
        assert_eq!(apart(o, o, [1.0, 0.0, 0.0]), None);
        assert!(apart(o, [f32::NAN, 0.0, 0.0], [1.0, 0.0, 0.0]).is_none());
    }
}
