//! Safe wrapper for the Zig `Img16` packed 4-bit grayscale image type.

use std::{ptr::NonNull, slice};

use impro_ffi as ffi;

use crate::{
    Error, ImageDimensions, Result, Resampling,
    binary::ImgBw,
    gv256::{GrayOperation, Img256, Kernel256},
    gv16::Freq16,
};

/// Owned packed 4-bit grayscale image backed by `Img16` from the C API.
#[derive(Debug)]
pub struct Img16 {
    pub(crate) pointer: NonNull<ffi::Img16>,
    dimensions: ImageDimensions,
    count: usize,
    byte_len: usize,
}

impl Img16 {
    /// Allocates a zero-initialized packed 4-bit grayscale image.
    pub fn new(cols: u16, rows: u16) -> Result<Self> {
        let dimensions = ImageDimensions::new(cols, rows);
        if !dimensions.is_valid() {
            return Err(Error::InvalidDimensions(dimensions));
        }

        let pointer = NonNull::new(unsafe { ffi::impro_img16_alloc(cols, rows) })
            .ok_or(Error::AllocationFailed("Img16"))?;
        Ok(Self::from_owned_pointer(pointer))
    }

    /// Quantizes an 8-bit grayscale image into packed 4-bit grayscale storage.
    pub fn from_img256(source: &Img256) -> Result<Self> {
        let image = Self::new(source.cols(), source.rows())?;
        unsafe { ffi::impro_img16_from_gray(source.pointer.as_ptr(), image.pointer.as_ptr()) };
        Ok(image)
    }

    /// Returns image dimensions.
    #[must_use]
    pub const fn dimensions(&self) -> ImageDimensions { self.dimensions }

    /// Returns the number of columns.
    #[must_use]
    pub const fn cols(&self) -> u16 { self.dimensions.cols }

    /// Returns the number of rows.
    #[must_use]
    pub const fn rows(&self) -> u16 { self.dimensions.rows }

    /// Returns the number of pixels.
    #[must_use]
    pub const fn len(&self) -> usize { self.count }

    /// Returns true when the image contains no pixels.
    #[must_use]
    pub const fn is_empty(&self) -> bool { self.count == 0 }

    /// Returns packed storage bytes, two pixels per byte.
    #[must_use]
    pub fn packed_pixels(&self) -> &[u8] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts(raw.pixels, self.byte_len) }
    }

    /// Returns mutable packed storage bytes, two pixels per byte.
    #[must_use]
    pub fn packed_pixels_mut(&mut self) -> &mut [u8] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts_mut(raw.pixels, self.byte_len) }
    }

    /// Expands this image into an 8-bit grayscale image.
    pub fn to_img256(&self) -> Result<Img256> {
        let image = Img256::new(self.cols(), self.rows())?;
        unsafe { ffi::impro_img16_to_gray(self.pointer.as_ptr(), image.pointer.as_ptr()) };
        Ok(image)
    }

    /// Computes the forward FFT of this image into a frequency-domain image.
    pub fn fft(&self) -> Result<Freq16> { Freq16::from_image(self) }

    /// Reconstructs this image from a frequency-domain image.
    pub fn inverse_fft(&mut self, source: &Freq16) -> Result<()> {
        self.require_same_dimensions(source.dimensions())?;
        unsafe { ffi::impro_img16_inverse_fft(self.pointer.as_ptr(), source.pointer.as_ptr()) };
        Ok(())
    }

    /// Applies an in-place packed 4-bit grayscale operation using `source`.
    pub fn apply(&mut self, operation: GrayOperation, source: &Self) -> Result<()> {
        self.require_same_dimensions(source.dimensions)?;
        unsafe {
            match operation {
                GrayOperation::AddSaturate => ffi::impro_img16_add_saturate(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::AddWrap => ffi::impro_img16_add_wrap(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::DiffSaturate => ffi::impro_img16_diff_saturate(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::DiffWrap => ffi::impro_img16_diff_wrap(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::Average => ffi::impro_img16_avg(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::Minimum => ffi::impro_img16_min(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::Maximum => ffi::impro_img16_max(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::HarmonicAverage => ffi::impro_img16_harm_avg(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::GeometricAverage => ffi::impro_img16_geom_avg(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::And => ffi::impro_img16_and(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::Or => ffi::impro_img16_or(self.pointer.as_ptr(), source.pointer.as_ptr()),
                GrayOperation::Xor => ffi::impro_img16_xor(self.pointer.as_ptr(), source.pointer.as_ptr()),
            }
        }
        Ok(())
    }

    /// Applies bitwise NOT to this image in place.
    pub fn invert(&mut self) { unsafe { ffi::impro_img16_not(self.pointer.as_ptr()) } }

    /// Thresholds this packed grayscale image into an existing packed binary image.
    pub fn threshold(&self, destination: &mut ImgBw, threshold: u8) -> Result<()> {
        self.require_same_dimensions(destination.dimensions())?;
        unsafe { ffi::impro_img16_threshold(self.pointer.as_ptr(), destination.pointer.as_ptr(), threshold) };
        Ok(())
    }

    /// Creates a packed binary image by thresholding this image.
    pub fn thresholded(&self, threshold: u8) -> Result<ImgBw> {
        let mut destination = ImgBw::new(self.cols(), self.rows())?;
        self.threshold(&mut destination, threshold)?;
        Ok(destination)
    }

    /// Applies a unified grayscale filter kernel into `destination`.
    pub fn filter_into(&self, kernel: &Kernel256, destination: &mut Self) -> Result<()> {
        self.require_same_dimensions(destination.dimensions)?;
        unsafe { ffi::impro_filter16(kernel.pointer.as_ptr(), self.pointer.as_ptr(), destination.pointer.as_ptr()) };
        Ok(())
    }

    /// Allocates and returns a filtered copy of this image.
    pub fn filtered(&self, kernel: &Kernel256) -> Result<Self> {
        let mut destination = Self::new(self.cols(), self.rows())?;
        self.filter_into(kernel, &mut destination)?;
        Ok(destination)
    }

    /// Resamples this image into `destination` using `strategy`.
    pub fn resample_into(&self, strategy: Resampling, destination: &mut Self) -> Result<()> {
        if self.pointer == destination.pointer {
            return Err(Error::AliasingNotSupported("resample"));
        }
        unsafe {
            ffi::impro_img16_resample(
                self.pointer.as_ptr(),
                destination.pointer.as_ptr(),
                strategy as u8,
            );
        }
        Ok(())
    }

    /// Creates a resampled image with the specified columns and rows using `strategy`.
    pub fn resample(&self, cols: u16, rows: u16, strategy: Resampling) -> Result<Self> {
        let mut destination = Self::new(cols, rows)?;
        self.resample_into(strategy, &mut destination)?;
        Ok(destination)
    }

    /// Resamples this image into `destination` using `kernel`.
    pub fn resample_kernel_into(&self, kernel: &Kernel256, destination: &mut Self) -> Result<()> {
        if self.pointer == destination.pointer {
            return Err(Error::AliasingNotSupported("resample_kernel"));
        }
        unsafe {
            ffi::impro_img16_resample_kernel(
                kernel.pointer.as_ptr(),
                self.pointer.as_ptr(),
                destination.pointer.as_ptr(),
            );
        }
        Ok(())
    }

    /// Creates a resampled image with the specified columns and rows using `kernel`.
    pub fn resample_kernel(&self, cols: u16, rows: u16, kernel: &Kernel256) -> Result<Self> {
        let mut destination = Self::new(cols, rows)?;
        self.resample_kernel_into(kernel, &mut destination)?;
        Ok(destination)
    }

    /// Crops or pads this image into `destination` at the specified offsets with a fill value.
    pub fn crop_into(&self, off_x: i32, off_y: i32, fill: u8, destination: &mut Self) -> Result<()> {
        if self.pointer == destination.pointer {
            return Err(Error::AliasingNotSupported("crop"));
        }
        unsafe {
            ffi::impro_img16_crop(
                self.pointer.as_ptr(),
                destination.pointer.as_ptr(),
                off_x,
                off_y,
                fill,
            );
        }
        Ok(())
    }

    /// Creates a cropped/padded image with the specified columns and rows.
    pub fn crop(&self, cols: u16, rows: u16, off_x: i32, off_y: i32, fill: u8) -> Result<Self> {
        let mut destination = Self::new(cols, rows)?;
        self.crop_into(off_x, off_y, fill, &mut destination)?;
        Ok(destination)
    }

    pub(crate) fn from_owned_pointer(pointer: NonNull<ffi::Img16>) -> Self {
        let raw = unsafe { pointer.as_ref() };
        let dimensions = ImageDimensions::new(raw.cols, raw.rows);
        debug_assert!(dimensions.is_valid());
        let count = dimensions.element_count();
        debug_assert_eq!(raw.size, count);
        Self { pointer, dimensions, count, byte_len: raw.byte_count }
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
        debug_assert_eq!(self.byte_len, raw.byte_count);
        debug_assert!(!raw.pixels.is_null());
    }
}

impl Drop for Img16 {
    fn drop(&mut self) { unsafe { ffi::impro_img16_free(self.pointer.as_ptr()) }; }
}

unsafe impl Send for Img16 {}
unsafe impl Sync for Img16 {}