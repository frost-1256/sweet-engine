//! Load-state shim for standalone inference.
//!
//! Unlike an in-process IME, a dedicated `llama-server` runs at full requested
//! thread count without background throttling.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadState {
    pub high_cpu: bool,
    pub high_memory: bool,
}

impl LoadState {
    pub const NORMAL: Self = Self {
        high_cpu: false,
        high_memory: false,
    };

    #[inline]
    pub const fn is_low_load(self) -> bool {
        self.high_cpu || self.high_memory
    }
}

#[inline]
pub fn state() -> LoadState {
    LoadState::NORMAL
}
