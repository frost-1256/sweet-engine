//! Cooperative cancellation of background conversion work.
//!
//! A frontend runs an obsolete-able conversion inside [`with_flag`]. A
//! reranker reads the flag with [`current`] and stops between steps once it
//! is set, for example when the user has already typed the next character.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

thread_local! {
    static CURRENT: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

static SIGNAL_LOCK: Mutex<u64> = Mutex::new(0);
static SIGNAL_CV: Condvar = Condvar::new();

/// Runs `f` with `flag` as the cancellation flag of the current thread.
pub fn with_flag<T>(flag: &Arc<AtomicBool>, f: impl FnOnce() -> T) -> T {
    with_current(Some(Arc::clone(flag)), f)
}

/// Runs `f` with `flag`, or with no flag, as the cancellation flag of the
/// current thread.
///
/// Work that moves to another thread must set the flag there even when it
/// has none: a thread pool worker that waits inside cancellable work can run
/// another caller's work, which must not see the first one's flag.
pub fn with_current<T>(flag: Option<Arc<AtomicBool>>, f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|current| *current.borrow_mut() = self.0.take());
        }
    }
    let _restore = Restore(CURRENT.with(|current| current.replace(flag)));
    f()
}

/// The cancellation flag of the current thread, if its work can be cancelled.
pub fn current() -> Option<Arc<AtomicBool>> {
    CURRENT.with(|current| current.borrow().clone())
}

/// Whether the current thread's work was cancelled.
pub fn is_cancelled() -> bool {
    CURRENT.with(|current| {
        current
            .borrow()
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    })
}

/// Marks `flag` as cancelled and immediately wakes any watcher blocked in
/// [`wait_until`].
pub fn signal(flag: &AtomicBool) {
    let mut seq = SIGNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    flag.store(true, Ordering::Release);
    *seq = seq.wrapping_add(1);
    SIGNAL_CV.notify_all();
}

/// Wakes any watcher blocked in [`wait_until`] after a completion flag changes.
pub fn wake() {
    let mut seq = SIGNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    *seq = seq.wrapping_add(1);
    SIGNAL_CV.notify_all();
}

/// Waits until either `cancel` or `done` becomes `true`.
/// Returns `true` when `cancel` was observed before `done`.
pub fn wait_until(cancel: &AtomicBool, done: &AtomicBool) -> bool {
    let mut seq = SIGNAL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if cancel.load(Ordering::Acquire) {
            return !done.load(Ordering::Acquire);
        }
        if done.load(Ordering::Acquire) {
            return false;
        }
        let (guard, _) = SIGNAL_CV
            .wait_timeout(seq, Duration::from_millis(5))
            .unwrap_or_else(|e| e.into_inner());
        seq = guard;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_applies_only_inside_with_flag() {
        let flag = Arc::new(AtomicBool::new(false));
        assert!(current().is_none());
        with_flag(&flag, || {
            assert!(!is_cancelled());
            flag.store(true, Ordering::Relaxed);
            assert!(is_cancelled());
            let inner = Arc::new(AtomicBool::new(false));
            with_flag(&inner, || assert!(!is_cancelled()));
            assert!(is_cancelled());
            with_current(None, || assert!(current().is_none()));
            assert!(is_cancelled());
        });
        assert!(current().is_none());
        assert!(!is_cancelled());
    }

    #[test]
    fn wait_until_wakes_on_signal_and_on_done() {
        let cancel = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let c = Arc::clone(&cancel);
        let d = Arc::clone(&done);
        let t = std::thread::spawn(move || wait_until(&c, &d));
        signal(&cancel);
        assert!(t.join().unwrap());

        let cancel2 = Arc::new(AtomicBool::new(false));
        let done2 = Arc::new(AtomicBool::new(false));
        let c2 = Arc::clone(&cancel2);
        let d2 = Arc::clone(&done2);
        let t2 = std::thread::spawn(move || wait_until(&c2, &d2));
        done2.store(true, Ordering::Release);
        wake();
        assert!(!t2.join().unwrap());
    }
}
