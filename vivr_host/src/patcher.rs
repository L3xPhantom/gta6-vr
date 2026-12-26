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
//! thread is held there, before it (or we) write anything, until the patcher has ended.

use std::time::{Duration, Instant};

use windows::core::{Owned, PWSTR};
use windows::Win32::Foundation::{LocalFree, HLOCAL, WAIT_OBJECT_0};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32,
};
use windows::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription, OpenThread, WaitForSingleObject,
    THREAD_QUERY_LIMITED_INFORMATION, THREAD_SYNCHRONIZE,
};

use crate::log;

/// The patcher's name (`larp-ultrawide/src/lib.rs`, `start_at`; vodka-continued 1.1.1).
const NAME: &str = "ultrawide-patcher";
/// It takes well under a second. If it never ends (a game it does not know: it looks for one for
/// half an hour), the game goes on as without this.
const LONGEST: Duration = Duration::from_secs(5);

/// Waits for the patcher to end, if there is one.
///
/// Not under the loader lock, and not from a thread the patcher waits for.
pub(crate) fn wait() {
    let start = Instant::now();
    let Some(thread) = find(NAME) else {
        return;
    };
    // SAFETY: a handle of ours, opened for this.
    let ended = unsafe { WaitForSingleObject(*thread, LONGEST.as_millis() as u32) };
    let ms = start.elapsed().as_millis();
    if ended == WAIT_OBJECT_0 {
        log!("loader: waited {ms} ms for the runtime's own patches of the game to be in");
    } else {
        log!("loader: the runtime's patcher of the game has not ended in {ms} ms: not waited for any more (the game may close at the start)");
    }
}

/// The thread of this process with that name.
fn find(name: &str) -> Option<Owned<windows::Win32::Foundation::HANDLE>> {
    // SAFETY: plain queries; every handle is closed by its `Owned`, the name by `LocalFree`.
    unsafe {
        let (process, own) = (GetCurrentProcessId(), GetCurrentThreadId());
        let all = Owned::new(CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0).ok()?);
        let mut entry = THREADENTRY32 {
            dwSize: size_of::<THREADENTRY32>() as u32,
            ..Default::default()
        };
        let mut more = Thread32First(*all, &mut entry).is_ok();
        while more {
            if entry.th32OwnerProcessID == process && entry.th32ThreadID != own {
                if let Ok(thread) = OpenThread(
                    THREAD_SYNCHRONIZE | THREAD_QUERY_LIMITED_INFORMATION,
                    false,
                    entry.th32ThreadID,
                ) {
                    let thread = Owned::new(thread);
                    let text = GetThreadDescription(*thread).unwrap_or(PWSTR::null());
                    if !text.is_null() {
                        let same = text.to_string().is_ok_and(|t| t == name);
                        LocalFree(Some(HLOCAL(text.0.cast())));
                        if same {
                            return Some(thread);
                        }
                    }
                }
            }
            more = Thread32Next(*all, &mut entry).is_ok();
        }
    }
    None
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
