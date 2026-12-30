//! What this computer has room for.
//!
//! The editor keeps decoded photos and half-made pictures so sliders answer
//! at once. How much was chosen for 16 GB and up; a computer with 8 keeps
//! half as much, and hands memory back the moment it is free.

use std::sync::OnceLock;

/// The computer's memory in bytes. `DARKROOM_INDEX_MEMORY_GB` stands in for
/// it, to try a smaller computer's limits on a larger one.
pub fn memory() -> u64 {
    static TOTAL: OnceLock<u64> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        if let Some(gb) = std::env::var("DARKROOM_INDEX_MEMORY_GB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
        {
            return gb << 30;
        }
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        system.total_memory()
    })
}

/// Under 12 GB: 8 in practice.
pub fn is_small() -> bool {
    memory() < 12 << 30
}

/// What a cache of `full` bytes may keep here.
pub fn room(full: usize) -> usize {
    if is_small() { full / 2 } else { full }
}

/// On a small computer the allocator gives freed memory back at once rather
/// than keeping it for the next picture: editing holds about half the memory,
/// and the heaviest sliders take up to half as long again.
#[cfg(not(all(target_os = "windows", target_arch = "aarch64")))]
pub fn spare_memory() {
    unsafe extern "C" {
        fn mi_option_set(option: i32, value: std::ffi::c_long);
    }
    /// `mi_option_purge_delay` in mimalloc.h, 2.x and 3.x alike.
    const PURGE_DELAY: i32 = 15;
    if is_small() {
        // SAFETY: mimalloc is the global allocator, and its options may be
        // set at any time.
        unsafe { mi_option_set(PURGE_DELAY, 0) }
    }
}
#[cfg(all(target_os = "windows", target_arch = "aarch64"))]
pub fn spare_memory() {}
