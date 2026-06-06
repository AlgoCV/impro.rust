//! Safe wrapper for the Zig `Ca256` histogram cellular-automation kernel type.

use impro_ffi as ffi;
use std::ptr::NonNull;

use crate::{Error, Result, gv256::Hist256};

/// Owned signed 1D histogram cellular-automation kernel backed by the C API.
#[derive(Debug)]
pub struct Ca256 {
    pub(crate) pointer: NonNull<ffi::impro_ca>,
}

impl Ca256 {
    /// Allocates a signed 1D histogram kernel.
    pub fn new(weights: &[i16], denominator: u32) -> Result<Self> {
        if weights.is_empty() {
            return Err(Error::InvalidKernel("width must be greater than zero"));
        }
        if weights.len() > Hist256::BIN_COUNT {
            return Err(Error::InvalidKernel("width must not exceed 256"));
        }
        if denominator == 0 {
            return Err(Error::InvalidKernel(
                "denominator must be greater than zero",
            ));
        }

        let pointer = NonNull::new(unsafe {
            ffi::impro_ca_alloc(weights.len() as u16, weights.as_ptr(), denominator)
        })
        .ok_or(Error::AllocationFailed("Ca256"))?;
        Ok(Self { pointer })
    }
}

impl Drop for Ca256 {
    fn drop(&mut self) {
        unsafe { ffi::impro_ca_free(self.pointer.as_ptr()) }
    }
}

// Kernel objects are immutable after construction and owned by this wrapper.
unsafe impl Send for Ca256 {}
// Kernel objects are immutable after construction and used through const C pointers.
unsafe impl Sync for Ca256 {}
