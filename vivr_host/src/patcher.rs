//! (0.5.61) The runtime's own patcher of the game kept apart from everyone else who writes to it.
//!
//! With an output the game does not list (`LARP_RESOLUTION=2880x1920`, the launcher's "Smooth"
//! profile) vodka-continued changes the game's code in memory from a thread of its own
//! (`ultrawide-patcher`, larp-ultrawide's `memory_patcher`): every millisecond it walks the
//! process's memory (`VirtualQuery`) and patches the first copy of the game it finds. At 3840x2160
//! that thread does not exist. Two accidents of its closed the game in its first second (exit code
//! -1073741819, before the runtime's crash report is on), both seen with their stacks:
//!
//! - While Windows loads the game there is for a moment a second, read-only view of its file. The
//!   patcher could find that one first, not notice that it cannot be made writable, and fault.
//! - The main thread writes to the same code right after the load (thread-local storage, zeroing
//!   loops, hooks; our loader too). Each makes the pages writable, writes, and puts back the
//!   protection it found: one put it back between the other's first and second step.
//!
//! So the patcher is shown (hook of the program's `VirtualQuery`, for its thread only) neither
//! views of files nor an image still being loaded, and the main thread, which maps the game with
//! the `LoadLibraryExW` that our loader hooks, is held there until the patcher has ended.
//! `VIVR_PATCHER=0` turns all of it off. Without the program's `LoadLibraryExW` import (the
//! loader's fallback) nothing of it is done.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use windows::core::{s, w, Owned};
use windows::Win32::Foundation::{LocalFree, HANDLE, HLOCAL, WAIT_OBJECT_0};
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows::Win32::System::Memory::{
    MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_IMAGE, MEM_RESERVE,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetCurrentThreadId, GetThreadDescription, GetThreadId, WaitForSingleObject,
    THREAD_QUERY_LIMITED_INFORMATION, THREAD_SYNCHRONIZE,
};

use crate::log;

/// ntdll's `NtGetNextThread(process, thread, access, attributes, flags, next)`: the thread after
/// the given one. Microseconds for a whole process; a ToolHelp snapshot takes every thread of the
/// system and 26 ms, in which the patcher came and went unseen.
type NtGetNextThread =
    unsafe extern "system" fn(HANDLE, HANDLE, u32, u32, u32, *mut *mut c_void) -> i32;
type VirtualQuery =
    unsafe extern "system" fn(*const c_void, *mut MEMORY_BASIC_INFORMATION, usize) -> usize;

/// The patcher's name (`larp-ultrawide/src/lib.rs`, `start_at`; vodka-continued 1.1.1).
const NAME: &str = "ultrawide-patcher";
/// It takes a few milliseconds. If it never ends (a game it does not know: it looks for one for
/// half an hour), the game goes on as without this.
const LONGEST: Duration = Duration::from_secs(5);

/// The patcher's thread id; 0 = not seen (nothing is hidden from anyone).
static THREAD: AtomicU32 = AtomicU32::new(0);
/// Loads by the program going on now.
static LOADING: AtomicUsize = AtomicUsize::new(0);
static ORIG_VIRTUAL_QUERY: AtomicUsize = AtomicUsize::new(0);

fn enabled() -> bool {
    !std::env::var("VIVR_PATCHER").is_ok_and(|v| matches!(v.trim(), "0" | "no" | "off" | "false"))
}

/// From `DllMain`, once the loader has its hook of `LoadLibraryExW`.
pub(crate) fn install() {
    if !enabled() {
        log!("loader: the runtime's patcher of the game is left alone (VIVR_PATCHER=0)");
        return;
    }
    let orig = original_virtual_query();
    if orig == 0 {
        log!("loader: no VirtualQuery in kernel32.dll: the runtime's patcher sees all memory");
        return;
    }
    // Before the slots change: a call through them finds it at once.
    ORIG_VIRTUAL_QUERY.store(orig, Ordering::SeqCst);
    // SAFETY: the program's own image, bound before any mod DLL loads; the hook has the signature
    // of what it replaces.
    let done = unsafe {
        let hook = hook_virtual_query as *const () as usize;
        crate::hooks::patch_imports("kernel32.dll", "VirtualQuery", hook)
    };
    match done {
        Some((_, n)) => log!("hook: the program's import kernel32.dll!VirtualQuery, {n} slot(s) (what the runtime's patcher of the game sees)"),
        None => log!("loader: the program does not import VirtualQuery: the runtime's patcher sees all memory"),
    }
    // Its first walks are before the game's load.
    look();
}

fn original_virtual_query() -> usize {
    // SAFETY: a library every process has, a function by its name.
    unsafe {
        GetModuleHandleW(w!("kernel32.dll"))
            .ok()
            .and_then(|m| GetProcAddress(m, s!("VirtualQuery")))
            .map_or(0, |f| f as usize)
    }
}

/// `VirtualQuery`, with some of the memory given as not there to the patcher's thread.
unsafe extern "system" fn hook_virtual_query(
    at: *const c_void,
    info: *mut MEMORY_BASIC_INFORMATION,
    len: usize,
) -> usize {
    let orig: VirtualQuery = std::mem::transmute(ORIG_VIRTUAL_QUERY.load(Ordering::Relaxed));
    let got = orig(at, info, len);
    let patcher = THREAD.load(Ordering::Relaxed);
    if patcher != 0
        && got >= size_of::<MEMORY_BASIC_INFORMATION>()
        && GetCurrentThreadId() == patcher
        && (*info).State == MEM_COMMIT
        // Read after the query: an image it found that is still being loaded finds this counted.
        && hidden((*info).Type == MEM_IMAGE, LOADING.load(Ordering::SeqCst))
    {
        (*info).State = MEM_RESERVE;
    }
    got
}

/// Whether the patcher is not to see a region now.
fn hidden(image: bool, loading: usize) -> bool {
    !image || loading != 0
}

/// A load by the program, from before it to after it.
pub(crate) struct Load {
    patcher: Option<Owned<HANDLE>>,
    counted: Counted,
}

/// One of [`LOADING`], given back however the load ends.
struct Counted;

impl Counted {
    fn new() -> Self {
        LOADING.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        LOADING.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Before the load. The patcher is looked for here: it can be done with its work a few milliseconds
/// after.
pub(crate) fn load_begins() -> Option<Load> {
    if !enabled() {
        return None;
    }
    let counted = Counted::new();
    Some(Load {
        patcher: look(),
        counted,
    })
}

impl Load {
    /// After the load: lets the patcher see the image, and if it is the game, waits for it to end.
    /// Not under the loader lock.
    pub(crate) fn ends(self, game: bool) {
        drop(self.counted);
        if !game {
            return;
        }
        let Some(thread) = &self.patcher else {
            log!("loader: no patcher of the runtime's to wait for (none is needed at the game's own output sizes)");
            return;
        };
        let start = Instant::now();
        // SAFETY: a handle of ours, opened for this, and so good after the thread's end.
        let ended = unsafe { WaitForSingleObject(**thread, LONGEST.as_millis() as u32) };
        let us = start.elapsed().as_micros();
        if ended == WAIT_OBJECT_0 {
            log!("loader: waited {us} us for the runtime's own patches of the game to be in");
        } else {
            log!("loader: the runtime's patcher of the game has not ended in {us} us ({:#x}): not waited for any more (the game may close at the start)", ended.0);
        }
    }
}

/// The patcher's thread, held open; its id is kept for the hook.
fn look() -> Option<Owned<HANDLE>> {
    let thread = find(NAME)?;
    // SAFETY: a live handle.
    THREAD.store(unsafe { GetThreadId(*thread) }, Ordering::SeqCst);
    Some(thread)
}

/// The thread of this process with that name.
fn find(name: &str) -> Option<Owned<HANDLE>> {
    // SAFETY: ntdll's own function by its name, with its signature; every handle it gives is closed
    // by its `Owned` and every name freed.
    unsafe {
        let next = GetProcAddress(
            GetModuleHandleW(w!("ntdll.dll")).ok()?,
            s!("NtGetNextThread"),
        )?;
        let next: NtGetNextThread = std::mem::transmute(next);
        let access = (THREAD_SYNCHRONIZE | THREAD_QUERY_LIMITED_INFORMATION).0;
        let mut last: Option<Owned<HANDLE>> = None;
        loop {
            let after = last.as_ref().map_or(HANDLE::default(), |t| **t);
            let mut thread = std::ptr::null_mut();
            if next(GetCurrentProcess(), after, access, 0, 0, &mut thread) < 0 {
                return None;
            }
            let thread = Owned::new(HANDLE(thread));
            if let Ok(text) = GetThreadDescription(*thread) {
                let same = text.to_string().is_ok_and(|t| t == name);
                LocalFree(Some(HLOCAL(text.0.cast())));
                if same {
                    return Some(thread);
                }
            }
            last = Some(thread);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_patcher_sees_only_images_and_only_when_nothing_loads() {
        assert!(!hidden(true, 0));
        assert!(hidden(true, 1));
        assert!(hidden(false, 0));
        assert!(hidden(false, 1));
    }

    #[test]
    fn a_thread_is_found_by_its_name_and_waited_for() {
        assert!(find("vivr no such thread").is_none());
        let (go, gone) = std::sync::mpsc::channel::<()>();
        let (up, started) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::Builder::new()
            .name("vivr patcher test".into())
            .spawn(move || {
                let _ = up.send(());
                let _ = gone.recv();
            })
            .unwrap();
        started.recv().unwrap();
        let thread = find("vivr patcher test").expect("the thread by its name");
        // SAFETY: a live handle.
        unsafe {
            assert_ne!(WaitForSingleObject(*thread, 0), WAIT_OBJECT_0);
            go.send(()).unwrap();
            assert_eq!(WaitForSingleObject(*thread, 10_000), WAIT_OBJECT_0);
        }
        worker.join().unwrap();
    }
}
