//! Safe wrapper for the Zig `Hist256` histogram type.

use impro_ffi as ffi;
use std::ptr::NonNull;

use crate::{Error, Result, gv256::Ca256};

/// In-place histogram operations exposed by the C API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistogramOperation {
    /// Saturating bin-wise addition.
    AddSaturate,
    /// Saturating bin-wise subtraction.
    DiffSaturate,
    /// Bin-wise bitwise AND.
    And,
    /// Bin-wise bitwise OR.
    Or,
    /// Bin-wise bitwise XOR.
    Xor,
}

impl HistogramOperation {
    /// All histogram operations supported by the C API.
    pub const ALL: [Self; 5] = [
        Self::AddSaturate,
        Self::DiffSaturate,
        Self::And,
        Self::Or,
        Self::Xor,
    ];

    fn apply(self, dst: *mut ffi::Hist256, src: *const ffi::Hist256) {
        unsafe {
            match self {
                Self::AddSaturate => ffi::impro_hist_add_saturate(dst, src),
                Self::DiffSaturate => ffi::impro_hist_diff_saturate(dst, src),
                Self::And => ffi::impro_hist_and(dst, src),
                Self::Or => ffi::impro_hist_or(dst, src),
                Self::Xor => ffi::impro_hist_xor(dst, src),
            }
        }
    }
}

/// Owned fixed 256-bin histogram backed by `Hist256` from the C API.
#[derive(Debug)]
pub struct Hist256 {
    pub(crate) pointer: NonNull<ffi::Hist256>,
}

impl Hist256 {
    /// Number of 8-bit grayscale bins.
    pub const BIN_COUNT: usize = 256;

    /// Allocates an empty histogram.
    pub fn new() -> Result<Self> {
        let pointer = NonNull::new(unsafe { ffi::impro_hist_alloc() })
            .ok_or(Error::AllocationFailed("Hist256"))?;
        Ok(Self { pointer })
    }

    /// Returns the number of pixels in the source image used to build this histogram.
    #[must_use]
    pub fn size(&self) -> u32 {
        unsafe { ffi::impro_hist_size(self.pointer.as_ptr()) }
    }

    /// Clears all bins and resets the source size to zero.
    pub fn clear(&mut self) {
        unsafe { ffi::impro_hist_clear(self.pointer.as_ptr()) }
    }

    /// Reads one bin count.
    #[must_use]
    pub fn count(&self, bin: u8) -> u32 {
        unsafe { ffi::impro_hist_bin(self.pointer.as_ptr(), bin) }
    }

    /// Copies all 256 bin counts into an array.
    #[must_use]
    pub fn counts(&self) -> [u32; Self::BIN_COUNT] {
        let mut counts = [0; Self::BIN_COUNT];
        unsafe { ffi::impro_hist_copy_counts(self.pointer.as_ptr(), counts.as_mut_ptr()) }
        counts
    }

    /// Applies an in-place histogram operation using `source`.
    pub fn apply(&mut self, operation: HistogramOperation, source: &Self) {
        operation.apply(self.pointer.as_ptr(), source.pointer.as_ptr());
    }

    /// Applies bin-wise bitwise NOT in place.
    pub fn invert(&mut self) {
        unsafe { ffi::impro_hist_not(self.pointer.as_ptr()) }
    }

    /// Applies `kernel` to this histogram and writes into `destination`.
    pub fn convolve(&self, kernel: &Ca256, destination: &mut Self) {
        unsafe {
            ffi::impro_hist_convolve(
                kernel.pointer.as_ptr(),
                self.pointer.as_ptr(),
                destination.pointer.as_ptr(),
            );
        }
    }

    /// Creates a histogram by applying `kernel` to this histogram.
    pub fn convolved(&self, kernel: &Ca256) -> Result<Self> {
        let mut destination = Self::new()?;
        self.convolve(kernel, &mut destination);
        Ok(destination)
    }
}

impl Drop for Hist256 {
    fn drop(&mut self) {
        unsafe { ffi::impro_hist_free(self.pointer.as_ptr()) }
    }
}

// The wrapper owns the allocation, and all mutating operations require `&mut self`.
unsafe impl Send for Hist256 {}
// Shared access only reads histogram data or uses it as a const C source.
unsafe impl Sync for Hist256 {}
