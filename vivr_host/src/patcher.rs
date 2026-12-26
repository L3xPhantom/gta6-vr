//! (0.5.61) The runtime's own patcher of the game, waited for before anyone else writes to it.
//!
//! With an output the game does not list (`LARP_RESOLUTION=2880x1920`, the launcher's "Smooth"
//! profile) vodka-continued changes the game's code in memory from a thread of its own
//! (`ultrawide-patcher`, larp-ultrawide's `memory_patcher`), which starts as soon as it sees the
//! game mapped. At the same time its main thread writes to the same code (thread-local storage,
//! zeroing loops, hooks), and so does our loader. Each of them makes the pages writable, writes,
//! and puts back the protection it found: when one puts it back between the other's first and
//! second step, the other's write is an access violation and the game closes in its first second
//! (exit code -1073741819, before the runtime's crash report is on). At 3840x2160 that thread does
//! not exist.
//!
//! The game is mapped by the main thread with `LoadLibraryExW`, which our loader hooks. So the main
//! thread is held there, before it (or we) write anything, until the patcher has ended. What the
//! patcher writes while Windows still maps the game is not covered.

use std::ffi::c_void;
use std::time::{Duration, Instant};

use windows::core::{s, w, Owned};
use windows::Win32::Foundation::{LocalFree, HANDLE, HLOCAL, WAIT_OBJECT_0};
use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetThreadDescription, WaitForSingleObject, THREAD_QUERY_LIMITED_INFORMATION,
    THREAD_SYNCHRONIZE,
};

use crate::log;

/// ntdll's `NtGetNextThread(process, thread, access, attributes, flags, next)`: the thread after
/// the given one. Microseconds for a whole process; a ToolHelp snapshot takes every thread of the
/// system and 26 ms, in which the patcher came and went unseen.
type NtGetNextThread =
    unsafe extern "system" fn(HANDLE, HANDLE, u32, u32, u32, *mut *mut c_void) -> i32;

/// The patcher's name (`larp-ultrawide/src/lib.rs`, `start_at`; vodka-continued 1.1.1).
const NAME: &str = "ultrawide-patcher";
/// It takes well under a second. If it never ends (a game it does not know: it looks for one for
/// half an hour), the game goes on as without this.
const LONGEST: Duration = Duration::from_secs(5);

/// The patcher, if it is there. To be asked for before the game is mapped: it can be done with its
/// work a few milliseconds after.
pub(crate) fn look() -> Option<Patcher> {
    find(NAME).map(Patcher)
}

/// The patcher's thread, held open so that its end is seen also when it has already come.
pub(crate) struct Patcher(Owned<HANDLE>);

impl Patcher {
    /// Waits for it to end. Not under the loader lock.
    pub(crate) fn wait(&self) {
        let start = Instant::now();
        // SAFETY: a handle of ours, opened for this.
        let ended = unsafe { WaitForSingleObject(*self.0, LONGEST.as_millis() as u32) };
        let us = start.elapsed().as_micros();
        if ended == WAIT_OBJECT_0 {
            log!("loader: waited {us} us for the runtime's own patches of the game to be in");
        } else {
            log!("loader: the runtime's patcher of the game has not ended in {us} us: not waited for any more (the game may close at the start)");
        }
    }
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
