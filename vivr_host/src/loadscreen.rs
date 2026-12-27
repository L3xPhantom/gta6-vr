//! (0.5.64, 0.5.70) The game does not stop itself for memory that is not set up yet.
//!
//! About five seconds after it is opened the game now and then stopped by itself (breakpoint
//! 0x80000003 at game+0x31F50, exit code -2147483645; 5 of 103 starts, at any output size, and
//! before this host did anything there). Read in its code from the stack of the fault: the first
//! drawings of the loading screen's object can come before the start-up task that sets up the
//! renderer's temporary memory (game+0xCC8170). That does no harm as long as the drawing has no
//! changed constants to copy. But another task marks the constants of all threads as changed just
//! before the object is made, and a drawing caught between the two asks an allocator that has
//! nothing yet, which takes that for "used up" and stops the game on purpose.
//!
//! The one call that asks for the constants' memory (in game+0x4E310F0) goes through a few
//! instructions of ours: while the allocator is not ready the function ends there, as it does when
//! no constants have changed. The game keeps their values, and the next drawings bind them again.
//! Each time it does is a close that did not happen, and is counted. (0.5.64 left out the whole
//! drawing instead, also the many that would have done no harm.) Setting `start_fixes`; like the
//! patcher's part of it, only where our loader has its hook of the program's `LoadLibraryExW`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use windows::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows::Win32::System::Memory::{
    VirtualProtect, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_PROTECTION_FLAGS,
};
use windows::Win32::System::Threading::GetCurrentProcess;

use crate::log;

// Game 1.0.2.1, read in its code from the stack of the fault.
/// In the function that copies changed drawing constants (+0x4E310F0): its call for 0x7FC bytes of
/// temporary memory, the frame below the fault.
const CALL_RVA: usize = 0x4E3_11F9;
const CALL: [u8; 5] = [0xE8, 0xC2, 0x07, 0x00, 0x00];
/// What it calls: the allocator's wrapper.
const ALLOCATE_RVA: usize = 0x4E3_19C0;
/// The function's way out, also taken when no constants have changed: `add rsp, 70h`, the saved
/// registers, `ret`.
const WAY_OUT_RVA: usize = 0x4E3_1198;
const WAY_OUT: [u8; 11] = [
    0x48, 0x83, 0xC4, 0x70, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5E, 0xC3,
];
/// The renderer's temporary memory is set up: the byte that its set-up (+0xCC8170) makes 1 after
/// all the fields the allocator (+0x31E30) reads; found by following the writes of the set-up in
/// its code. Nothing was found that makes it 0 again.
const READY_RVA: usize = 0x77A_E1C0;

/// Requests for memory that was not there yet: each would have stopped the game.
static AVOIDED: AtomicU32 = AtomicU32::new(0);

/// Called in place of the allocator: on to it with every argument register as it came if the
/// `ready` byte is 1; else counts, drops its own return address and leaves the calling function by
/// its way out.
fn stub(ready: usize, allocate: usize, count: usize, way_out: usize) -> Vec<u8> {
    let mut c = vec![0x48, 0xB8]; // mov rax, ready
    c.extend((ready as u64).to_le_bytes());
    c.extend([0x80, 0x38, 0x01]); // cmp byte ptr [rax], 1
    c.extend([0x75, 0x0C]); // jne not_ready
    c.extend([0x48, 0xB8]); // mov rax, allocate
    c.extend((allocate as u64).to_le_bytes());
    c.extend([0xFF, 0xE0]); // jmp rax
    c.extend([0x48, 0xB8]); // not_ready: mov rax, count
    c.extend((count as u64).to_le_bytes());
    c.extend([0xF0, 0xFF, 0x00]); // lock inc dword ptr [rax]
    c.extend([0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
    c.extend([0x48, 0xB8]); // mov rax, way_out
    c.extend((way_out as u64).to_le_bytes());
    c.extend([0xFF, 0xE0]); // jmp rax
    c
}

/// The game was mapped at `base` by the thread this runs on, and none of its code has run.
pub(crate) fn install(base: usize) {
    if !crate::config::get().start_fixes {
        return;
    }
    // SAFETY: inside the mapped image (the caller checked its size).
    let code =
        |rva: usize, len| unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) };
    let (call, out) = (code(CALL_RVA, CALL.len()), code(WAY_OUT_RVA, WAY_OUT.len()));
    if call != CALL || out != WAY_OUT {
        log!("start: the game's code for the drawing constants is not the expected one (found {call:02x?}, {out:02x?}): left as it is");
        return;
    }
    let site = base + CALL_RVA;
    let Some(page) = crate::loader::alloc_near(site) else {
        log!("start: no memory free within 2 GB of the game: the drawing constants are left as they are");
        return;
    };
    let code = stub(
        base + READY_RVA,
        base + ALLOCATE_RVA,
        AVOIDED.as_ptr() as usize,
        base + WAY_OUT_RVA,
    );
    // Within reach by `alloc_near`.
    let to = (page as i64 - (site as i64 + 5)) as i32;
    // SAFETY: a fresh page of ours; then the four bytes of a call checked above, while no code of
    // the game runs. The page and the counter (this DLL is never unloaded) stay for good.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), page as *mut u8, code.len());
        let mut old = PAGE_PROTECTION_FLAGS(0);
        let _ = VirtualProtect(page as *const c_void, 4096, PAGE_EXECUTE_READ, &mut old);
        if VirtualProtect(site as *const c_void, 5, PAGE_EXECUTE_READWRITE, &mut old).is_err() {
            log!("start: the game's code could not be made writable: the drawing constants are left as they are");
            return;
        }
        ((site + 1) as *mut i32).write_unaligned(to);
        let mut back = PAGE_PROTECTION_FLAGS(0);
        let _ = VirtualProtect(site as *const c_void, 5, old, &mut back);
        let _ = FlushInstructionCache(GetCurrentProcess(), Some(site as *const c_void), 5);
    }
    log!("start: the drawing constants wait for the renderer's memory (call at {site:#x} -> {page:#x})");
    std::thread::spawn(move || report(base + READY_RVA));
}

/// Says how often it was needed, once the memory is there.
fn report(ready: usize) {
    for _ in 0..2400 {
        std::thread::sleep(Duration::from_millis(50));
        // SAFETY: a byte of the mapped image, which stays for good.
        if unsafe { (ready as *const u8).read_volatile() } == 1 {
            // A drawing that saw it not ready has counted by then.
            std::thread::sleep(Duration::from_millis(200));
            let n = AVOIDED.load(Ordering::Relaxed);
            log!(
                "start: the renderer's memory is there; asked for too early {n} time(s){}",
                if n > 0 {
                    ": the game would have closed"
                } else {
                    ""
                }
            );
            return;
        }
    }
    log!(
        "start: the renderer's memory was not set up in two minutes; asked for {} time(s)",
        AVOIDED.load(Ordering::Relaxed)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE};

    #[test]
    fn the_call_checked_is_the_one_to_the_allocator() {
        let rel = i32::from_le_bytes(CALL[1..].try_into().unwrap());
        let end = (CALL_RVA + CALL.len()) as i64;
        assert_eq!(CALL[0], 0xE8);
        assert_eq!(end + rel as i64, ALLOCATE_RVA as i64);
    }

    extern "system" fn allocate(size: u64, two: u64) -> u64 {
        size * 10 + two
    }

    /// A function with the game's way out: calls the stub and adds 1 to what it gives.
    #[test]
    fn it_allocates_when_ready_and_leaves_the_function_when_not() {
        let ready = Box::leak(Box::new(0u8)) as *mut u8;
        let count = Box::leak(Box::new(0u32)) as *mut u32;
        // SAFETY: a page of our own with the code under test.
        unsafe {
            let kind = MEM_COMMIT | MEM_RESERVE;
            let page = VirtualAlloc(None, 4096, kind, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!page.is_null());
            let mut f = vec![0x41, 0x56, 0x56, 0x57, 0x55, 0x53]; // push r14, rsi, rdi, rbp, rbx
            f.extend([0x48, 0x83, 0xEC, 0x70]); // sub rsp, 70h
            f.extend([0x48, 0xC7, 0xC3, 0x07, 0, 0, 0]); // mov rbx, 7 (to be given back)
            let next = f.len() + 5;
            f.push(0xE8); // call stub, at + 256
            f.extend((256 - next as i32).to_le_bytes());
            f.extend([0x48, 0xFF, 0xC0]); // inc rax
            let way_out = f.len();
            f.extend(WAY_OUT);
            std::ptr::copy_nonoverlapping(f.as_ptr(), page, f.len());
            let code = stub(
                ready as usize,
                allocate as *const () as usize,
                count as usize,
                page as usize + way_out,
            );
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.add(256), code.len());
            let run: extern "system" fn(u64, u64) -> u64 = std::mem::transmute(page);
            // Not ready: out by the way out, without the `inc`.
            assert_eq!(run(4, 2), page as u64 + way_out as u64);
            assert_eq!(count.read_volatile(), 1);
            ready.write_volatile(1);
            assert_eq!(run(4, 2), 43);
            assert_eq!(run(5, 0), 51);
            assert_eq!(count.read_volatile(), 1);
        }
    }
}
