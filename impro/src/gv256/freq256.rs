//! Safe wrapper for the Zig `Freq256` frequency-domain image type.

use std::{ptr::NonNull, slice};

use impro_ffi as ffi;

use crate::{Error, ImageDimensions, Result, gv256::{Fft, Img256}};

/// Owned 2D frequency spectrum backed by `Freq256` from the C API.
#[derive(Debug)]
pub struct Freq256 {
    pub(crate) pointer: NonNull<ffi::Freq256>,
    dimensions: ImageDimensions,
    count: usize,
}

impl Freq256 {
    /// Allocates a zero-initialized frequency-domain image.
    pub fn new(cols: u16, rows: u16) -> Result<Self> {
        let dimensions = ImageDimensions::new(cols, rows);
        if !dimensions.is_valid() {
            return Err(Error::InvalidDimensions(dimensions));
        }

        let pointer = NonNull::new(unsafe { ffi::impro_freq256_alloc(cols, rows) })
            .ok_or(Error::AllocationFailed("Freq256"))?;
        Ok(Self::from_owned_pointer(pointer))
    }

    /// Computes the forward FFT of `source` into a new frequency-domain image.
    /// Allocates a fresh `Fft` workspace internally; callers that perform many
    /// transforms should allocate their own `Fft` and call [`Fft::forward`].
    pub fn from_image(source: &Img256) -> Result<Self> {
        let mut frequency = Self::new(source.cols(), source.rows())?;
        let mut work = Fft::new(source.cols(), source.rows())?;
        work.forward(&mut frequency, source)?;
        Ok(frequency)
    }

    /// Returns spectrum dimensions.
    #[must_use]
    pub const fn dimensions(&self) -> ImageDimensions { self.dimensions }

    /// Returns the number of columns.
    #[must_use]
    pub const fn cols(&self) -> u16 { self.dimensions.cols }

    /// Returns the number of rows.
    #[must_use]
    pub const fn rows(&self) -> u16 { self.dimensions.rows }

    /// Returns the number of complex coefficients.
    #[must_use]
    pub const fn len(&self) -> usize { self.count }

    /// Returns true when the spectrum contains no coefficients.
    #[must_use]
    pub const fn is_empty(&self) -> bool { self.count == 0 }

    /// Gives read-only access to the real coefficient plane.
    #[must_use]
    pub fn real(&self) -> &[i32] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts(raw.real, self.count) }
    }

    /// Gives read-only access to the imaginary coefficient plane.
    #[must_use]
    pub fn imag(&self) -> &[i32] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts(raw.imag, self.count) }
    }

    pub(crate) fn from_owned_pointer(pointer: NonNull<ffi::Freq256>) -> Self {
        let raw = unsafe { pointer.as_ref() };
        let dimensions = ImageDimensions::new(raw.cols, raw.rows);
        debug_assert!(dimensions.is_valid());
        let count = dimensions.element_count();
        debug_assert_eq!(raw.size, count);
        Self { pointer, dimensions, count }
    }

    fn assert_invariants(&self) {
        let raw = unsafe { self.pointer.as_ref() };
        debug_assert_eq!(self.dimensions.cols, raw.cols);
        debug_assert_eq!(self.dimensions.rows, raw.rows);
        debug_assert_eq!(self.count, raw.size);
        debug_assert!(!raw.real.is_null());
        debug_assert!(!raw.imag.is_null());
    }
}

impl Drop for Freq256 {
    fn drop(&mut self) { unsafe { ffi::impro_freq256_free(self.pointer.as_ptr()) }; }
}

unsafe impl Send for Freq256 {}
unsafe impl Sync for Freq256 {}