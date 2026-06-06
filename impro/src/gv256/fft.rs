//! Safe wrapper for the Zig `Fft` scratch + twiddle workspace.

use std::ptr::NonNull;

use impro_ffi as ffi;

use crate::{Error, ImageDimensions, Result, gv256::{Freq256, Img256}};

/// Owned FFT scratch + precomputed twiddle workspace shared by `Freq256`
/// forward and inverse transforms. Allocate it once for a given
/// `cols x rows` and reuse it across many transforms of the same size.
///
/// The scratch planes are cleared at the entry of every transform, so the
/// same `Fft` instance may serve both directions interchangeably.
#[derive(Debug)]
pub struct Fft {
    pub(crate) pointer: NonNull<ffi::Fft>,
    dimensions: ImageDimensions,
}

impl Fft {
    /// Allocates a workspace sized for the given spectrum dimensions.
    pub fn new(cols: u16, rows: u16) -> Result<Self> {
        let dimensions = ImageDimensions::new(cols, rows);
        if !dimensions.is_valid() {
            return Err(Error::InvalidDimensions(dimensions));
        }

        let pointer = NonNull::new(unsafe { ffi::impro_fft_alloc(cols, rows) })
            .ok_or(Error::AllocationFailed("Fft"))?;
        Ok(Self { pointer, dimensions })
    }

    /// Returns workspace dimensions.
    #[must_use]
    pub const fn dimensions(&self) -> ImageDimensions { self.dimensions }

    /// Returns the number of columns.
    #[must_use]
    pub const fn cols(&self) -> u16 { self.dimensions.cols }

    /// Returns the number of rows.
    #[must_use]
    pub const fn rows(&self) -> u16 { self.dimensions.rows }

    /// Computes the forward FFT of `source` into `dst` using this workspace's
    /// precomputed twiddles and scratch buffers.
    pub fn forward(&mut self, dst: &mut Freq256, source: &Img256) -> Result<()> {
        self.require_matching(dst.dimensions())?;
        if dst.dimensions() != source.dimensions() {
            return Err(Error::IncompatibleDimensions {
                expected: dst.dimensions(),
                actual: source.dimensions(),
            });
        }
        unsafe {
            ffi::impro_fft_forward(
                self.pointer.as_ptr(),
                dst.pointer.as_ptr(),
                source.pointer.as_ptr(),
            )
        };
        Ok(())
    }

    /// Reconstructs an `Img256` from a `Freq256` spectrum using this workspace
    /// (scratch planes are cleared on entry).
    pub fn inverse(&mut self, dst: &mut Img256, source: &Freq256) -> Result<()> {
        self.require_matching(source.dimensions())?;
        if dst.dimensions() != source.dimensions() {
            return Err(Error::IncompatibleDimensions {
                expected: source.dimensions(),
                actual: dst.dimensions(),
            });
        }
        unsafe {
            ffi::impro_fft_inverse(
                self.pointer.as_ptr(),
                dst.pointer.as_ptr(),
                source.pointer.as_ptr(),
            )
        };
        Ok(())
    }

    fn require_matching(&self, other: ImageDimensions) -> Result<()> {
        if self.dimensions != other {
            return Err(Error::IncompatibleDimensions {
                expected: self.dimensions,
                actual: other,
            });
        }
        Ok(())
    }
}

impl Drop for Fft {
    fn drop(&mut self) { unsafe { ffi::impro_fft_free(self.pointer.as_ptr()) }; }
}

unsafe impl Send for Fft {}
unsafe impl Sync for Fft {}
