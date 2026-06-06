//! Safe wrapper for the Zig `Freq16` frequency-domain image type.

use std::{ptr::NonNull, slice};

use impro_ffi as ffi;

use crate::{Error, ImageDimensions, Result, gv16::Img16};

/// Owned 2D frequency spectrum backed by `Freq16` from the C API.
#[derive(Debug)]
pub struct Freq16 {
    pub(crate) pointer: NonNull<ffi::Freq16>,
    dimensions: ImageDimensions,
    count: usize,
}

impl Freq16 {
    /// Allocates a zero-initialized frequency-domain image.
    pub fn new(cols: u16, rows: u16) -> Result<Self> {
        let dimensions = ImageDimensions::new(cols, rows);
        if !dimensions.is_valid() {
            return Err(Error::InvalidDimensions(dimensions));
        }

        let pointer = NonNull::new(unsafe { ffi::impro_freq16_alloc(cols, rows) })
            .ok_or(Error::AllocationFailed("Freq16"))?;
        Ok(Self::from_owned_pointer(pointer))
    }

    /// Computes the forward FFT of `source` into a new frequency-domain image.
    pub fn from_image(source: &Img16) -> Result<Self> {
        let mut frequency = Self::new(source.cols(), source.rows())?;
        frequency.fft(source)?;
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

    /// Computes the forward FFT of `source` into this spectrum.
    pub fn fft(&mut self, source: &Img16) -> Result<()> {
        self.require_same_dimensions(source.dimensions())?;
        unsafe { ffi::impro_freq16_fft(self.pointer.as_ptr(), source.pointer.as_ptr()) };
        Ok(())
    }

    pub(crate) fn from_owned_pointer(pointer: NonNull<ffi::Freq16>) -> Self {
        let raw = unsafe { pointer.as_ref() };
        let dimensions = ImageDimensions::new(raw.cols, raw.rows);
        debug_assert!(dimensions.is_valid());
        let count = dimensions.element_count();
        debug_assert_eq!(raw.size, count);
        Self { pointer, dimensions, count }
    }

    fn require_same_dimensions(&self, actual: ImageDimensions) -> Result<()> {
        if self.dimensions != actual {
            return Err(Error::IncompatibleDimensions { expected: self.dimensions, actual });
        }
        Ok(())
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

impl Drop for Freq16 {
    fn drop(&mut self) { unsafe { ffi::impro_freq16_free(self.pointer.as_ptr()) }; }
}

unsafe impl Send for Freq16 {}
unsafe impl Sync for Freq16 {}