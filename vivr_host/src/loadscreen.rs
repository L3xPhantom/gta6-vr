//! (0.5.64) The game's loading screen is not drawn before the memory it is drawn with is there.
//!
//! About five seconds after it is opened the game now and then stopped by itself (breakpoint
//! 0x80000003 at game+0x31F50, exit code -2147483645; 5 of 103 starts, at any output size, and
//! before this host did anything there). It is a race of the game's own start: the render thread
//! draws a frame of the loading screen (game+0x4FD1B20) as soon as the screen's object exists, but
//! the start-up task that makes that object is a condition of the one that sets up the renderer's
//! temporary memory (game+0xCC8170). A frame drawn in between asks an allocator that has nothing
//! yet, which takes that for "used up" and stops the game on purpose.
//!
//! The call that draws the object goes through a few instructions of ours: while the allocator is
//! not ready it is left out, as the game itself does while the object does not exist, and the next
//! frame tries again. The other caller of the same function (game+0x17BF82E) asks it for nothing
//! from that memory (dl = 0) and is left alone. Setting `start_fixes`; like the patcher's
//! part of it, only where our loader has its hook of the program's `LoadLibraryExW`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use windows::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows::Win32::System::Memory::{
    VirtualProtect, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_PROTECTION_FLAGS,
};
use windows::Win32::System::Threading::GetCurrentProcess;

use crate::log;

// Game 1.0.2.1, read in its code from the stack of the fault.
/// The loading screen's frame: `mov rcx, [object]; test rcx, rcx; je +7; mov dl, 1; call draw`.
/// From the `test` on, to the end of the call.
const CALL_WITH_LEAD_RVA: usize = 0x4FD_1C32;
const CALL_WITH_LEAD: [u8; 12] = [
    0x48, 0x85, 0xC9, 0x74, 0x07, 0xB2, 0x01, 0xE8, 0x52, 0x05, 0x15, 0xFB,
];
/// The call itself in it (5 bytes, at +0x4FD1C39).
const CALL_AT: usize = 7;
/// What it calls: draws the loading screen's object (rcx = object, dl = 1; no result used).
const DRAW_RVA: usize = 0x12_2190;
/// The renderer's temporary memory is set up: the byte that its set-up (+0xCC8170) makes 1 after
/// all the fields the allocator (+0x31E30) reads; found by following the writes of the set-up in
/// its code. Nothing was found that makes it 0 again.
const READY_RVA: usize = 0x77A_E1C0;

/// The call goes through [`stub`].
static INSTALLED: AtomicBool = AtomicBool::new(false);
/// Frames of the loading screen left without its object.
static LEFT_OUT: AtomicU32 = AtomicU32::new(0);

/// `ready` byte not 1: count and return; else go on to `draw` with every argument register as it
/// came. A leaf without stack use: nothing to unwind.
fn stub(ready: usize, draw: usize, count: usize) -> Vec<u8> {
    let mut c = vec![0x48, 0xB8]; // mov rax, ready
    c.extend((ready as u64).to_le_bytes());
    c.extend([0x80, 0x38, 0x01]); // cmp byte ptr [rax], 1
    c.extend([0x75, 0x0C]); // jne left_out
    c.extend([0x48, 0xB8]); // mov rax, draw
    c.extend((draw as u64).to_le_bytes());
    c.extend([0xFF, 0xE0]); // jmp rax
    c.extend([0x48, 0xB8]); // left_out: mov rax, count
    c.extend((count as u64).to_le_bytes());
    c.extend([0xF0, 0xFF, 0x00]); // lock inc dword ptr [rax]
    c.push(0xC3); // ret
    c
}

/// The game was mapped at `base` by the thread this runs on, and none of its code has run.
pub(crate) fn install(base: usize) {
    if !crate::config::get().start_fixes {
        return;
    }
    let lead = base + CALL_WITH_LEAD_RVA;
    // SAFETY: inside the mapped image (the caller checked its size).
    let found = unsafe { std::slice::from_raw_parts(lead as *const u8, CALL_WITH_LEAD.len()) };
    if found != CALL_WITH_LEAD {
        log!("start: the loading screen's code is not the expected one (found {found:02x?}): left as it is");
        return;
    }
    let site = lead + CALL_AT;
    let Some(page) = crate::loader::alloc_near(site) else {
        log!("start: no memory free within 2 GB of the game: the loading screen is left as it is");
        return;
    };
    let code = stub(
        base + READY_RVA,
        base + DRAW_RVA,
        LEFT_OUT.as_ptr() as usize,
    );
    // Within reach by `alloc_near`.
    let call = (page as i64 - (site as i64 + 5)) as i32;
    // SAFETY: a fresh page of ours; then the four bytes of a call checked above, while no code of
    // the game runs. The page and the counter (this DLL is never unloaded) stay for good.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
        let mut old = PAGE_PROTECTION_FLAGS(0);
        let _ = VirtualProtect(page as *const c_void, 4096, PAGE_EXECUTE_READ, &mut old);
        if VirtualProtect(site as *const c_void, 5, PAGE_EXECUTE_READWRITE, &mut old).is_err() {
            log!("start: the game's code could not be made writable: the loading screen is left as it is");
            return;
        }
        ((site + 1) as *mut i32).write_unaligned(call);
        let mut back = PAGE_PROTECTION_FLAGS(0);
        let _ = VirtualProtect(site as *const c_void, 5, old, &mut back);
        let _ = FlushInstructionCache(GetCurrentProcess(), Some(site as *const c_void), 5);
    }
    INSTALLED.store(true, Ordering::SeqCst);
    log!("start: the loading screen waits for the renderer's memory (call at {site:#x} -> {page:#x})");
}

/// Once, when the game has come as far as its HUD.
pub(crate) fn report() {
    if !INSTALLED.load(Ordering::SeqCst) {
        return;
    }
    let n = LEFT_OUT.load(Ordering::Relaxed);
    log!("start: {n} frame(s) of the loading screen left out because the renderer's memory was not there yet{}",
        if n > 0 { " (the game would have closed)" } else { "" });
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE};

    #[test]
    fn the_call_checked_is_the_one_to_the_drawing_function() {
        let rel = i32::from_le_bytes(CALL_WITH_LEAD[CALL_AT + 1..].try_into().unwrap());
        assert_eq!(CALL_WITH_LEAD[CALL_AT], 0xE8);
        let end = (CALL_WITH_LEAD_RVA + CALL_WITH_LEAD.len()) as i64;
        assert_eq!(end + rel as i64, DRAW_RVA as i64);
    }

    extern "system" fn draw(object: *mut u64, how: u8) {
        // SAFETY: the test's own number.
        unsafe { *object += u64::from(how) };
    }

    #[test]
    fn it_draws_only_when_ready() {
        let ready = Box::leak(Box::new(0u8));
        let count = Box::leak(Box::new(0u32));
        let at = ready as *mut u8;
        let code = stub(
            at as usize,
            draw as *const () as usize,
            count as *const u32 as usize,
        );
        let mut object = 0u64;
        // SAFETY: a page of our own with the code under test.
        unsafe {
            let kind = MEM_COMMIT | MEM_RESERVE;
            let page = VirtualAlloc(None, 4096, kind, PAGE_EXECUTE_READWRITE);
            assert!(!page.is_null());
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.cast(), code.len());
            let run: extern "system" fn(*mut u64, u8) = std::mem::transmute(page);
            run(&mut object, 1);
            assert_eq!((object, std::ptr::read_volatile(count)), (0, 1));
            at.write_volatile(1);
            run(&mut object, 1);
            run(&mut object, 1);
            assert_eq!((object, std::ptr::read_volatile(count)), (2, 1));
        }
    }
}
