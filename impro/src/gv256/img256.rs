//! Safe wrapper for the Zig `Img256` grayscale image type.

use std::slice;

use impro_ffi as ffi;
use std::ptr::NonNull;

use crate::{
    Error, ImageDimensions, Result, Resampling,
    binary::ImgBw,
    gv256::{Fft, Freq256, Hist256, Kernel256},
};

/// In-place grayscale operations exposed by the C API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrayOperation {
    /// Saturating addition.
    AddSaturate,
    /// Wrapping addition.
    AddWrap,
    /// Saturating subtraction.
    DiffSaturate,
    /// Wrapping subtraction.
    DiffWrap,
    /// Per-pixel arithmetic average.
    Average,
    /// Per-pixel minimum.
    Minimum,
    /// Per-pixel maximum.
    Maximum,
    /// Per-pixel harmonic average.
    HarmonicAverage,
    /// Per-pixel geometric average.
    GeometricAverage,
    /// Per-pixel bitwise AND.
    And,
    /// Per-pixel bitwise OR.
    Or,
    /// Per-pixel bitwise XOR.
    Xor,
}

impl GrayOperation {
    /// All grayscale operations supported by the C API.
    pub const ALL: [Self; 12] = [
        Self::AddSaturate,
        Self::AddWrap,
        Self::DiffSaturate,
        Self::DiffWrap,
        Self::Average,
        Self::Minimum,
        Self::Maximum,
        Self::HarmonicAverage,
        Self::GeometricAverage,
        Self::And,
        Self::Or,
        Self::Xor,
    ];

    fn apply(self, dst: *mut ffi::Img256, src: *const ffi::Img256) {
        unsafe {
            match self {
                Self::AddSaturate => ffi::impro_img256_add_saturate(dst, src),
                Self::AddWrap => ffi::impro_img256_add_wrap(dst, src),
                Self::DiffSaturate => ffi::impro_img256_diff_saturate(dst, src),
                Self::DiffWrap => ffi::impro_img256_diff_wrap(dst, src),
                Self::Average => ffi::impro_img256_avg(dst, src),
                Self::Minimum => ffi::impro_img256_min(dst, src),
                Self::Maximum => ffi::impro_img256_max(dst, src),
                Self::HarmonicAverage => ffi::impro_img256_harm_avg(dst, src),
                Self::GeometricAverage => ffi::impro_img256_geom_avg(dst, src),
                Self::And => ffi::impro_img256_and(dst, src),
                Self::Or => ffi::impro_img256_or(dst, src),
                Self::Xor => ffi::impro_img256_xor(dst, src),
            }
        }
    }
}

/// Owned 8-bit grayscale image backed by `Img256` from the C API.
#[derive(Debug)]
pub struct Img256 {
    pub(crate) pointer: NonNull<ffi::Img256>,
    dimensions: ImageDimensions,
    count: usize,
}

impl Img256 {
    /// Allocates a zero-initialized grayscale image.
    pub fn new(cols: u16, rows: u16) -> Result<Self> {
        let dimensions = ImageDimensions::new(cols, rows);
        if !dimensions.is_valid() {
            return Err(Error::InvalidDimensions(dimensions));
        }

        let pointer = NonNull::new(unsafe { ffi::impro_img256_alloc(cols, rows) })
            .ok_or(Error::AllocationFailed("Img256"))?;
        Ok(Self::from_owned_pointer(pointer))
    }

    /// Allocates a grayscale image and copies `pixels` into row-major storage.
    pub fn from_pixels(cols: u16, rows: u16, pixels: &[u8]) -> Result<Self> {
        let mut image = Self::new(cols, rows)?;
        image.replace_pixels(pixels)?;
        Ok(image)
    }


    /// Returns image dimensions.
    #[must_use]
    pub const fn dimensions(&self) -> ImageDimensions {
        self.dimensions
    }

    /// Returns the number of columns.
    #[must_use]
    pub const fn cols(&self) -> u16 {
        self.dimensions.cols
    }

    /// Returns the number of rows.
    #[must_use]
    pub const fn rows(&self) -> u16 {
        self.dimensions.rows
    }

    /// Returns the number of pixels in row-major order.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns true when the image contains no pixels.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Gives read-only access to the contiguous pixel buffer.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts(raw.pixels, self.count) }
    }

    /// Gives mutable access to the contiguous pixel buffer.
    #[must_use]
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts_mut(raw.pixels, self.count) }
    }

    /// Copies all pixels into a Rust vector.
    #[must_use]
    pub fn read_pixels(&self) -> Vec<u8> {
        self.pixels().to_vec()
    }

    /// Replaces all pixels from a row-major slice.
    pub fn replace_pixels(&mut self, pixels: &[u8]) -> Result<()> {
        if pixels.len() != self.count {
            return Err(Error::InvalidElementCount {
                expected: self.count,
                actual: pixels.len(),
            });
        }

        self.pixels_mut().copy_from_slice(pixels);
        Ok(())
    }


    /// Computes the forward FFT of this image into a frequency-domain image.
    /// Allocates a fresh `Fft` workspace internally; callers that perform many
    /// transforms should allocate their own [`Fft`] and call
    /// [`Freq256::fft`] directly.
    pub fn fft(&self) -> Result<Freq256> {
        Freq256::from_image(self)
    }

    /// Allocates and reconstructs a grayscale image from a frequency-domain image.
    /// Allocates a fresh `Fft` workspace internally; callers that perform many
    /// transforms should allocate their own [`Fft`] and call [`Fft::inverse`].
    pub fn from_inverse_fft(source: &Freq256) -> Result<Self> {
        let mut image = Self::new(source.cols(), source.rows())?;
        let mut work = Fft::new(source.cols(), source.rows())?;
        work.inverse(&mut image, source)?;
        Ok(image)
    }

    /// Applies an in-place binary grayscale operation using `source`.
    pub fn apply(&mut self, operation: GrayOperation, source: &Self) -> Result<()> {
        self.require_same_dimensions(source.dimensions)?;
        operation.apply(self.pointer.as_ptr(), source.pointer.as_ptr());
        Ok(())
    }

    /// Applies bitwise NOT to this image in place.
    pub fn invert(&mut self) {
        unsafe { ffi::impro_img256_not(self.pointer.as_ptr()) }
    }

    /// Linearly stretches the `[lo, hi]` intensity range onto the full `0..=255` diapason.
    /// Returns `Err(Error::InvalidRange)` when `lo >= hi`.
    pub fn hist_scale(&mut self, lo: u8, hi: u8) -> Result<()> {
        if lo >= hi {
            return Err(Error::InvalidRange { lo, hi });
        }
        unsafe { ffi::impro_img256_hist_scale(self.pointer.as_ptr(), lo, hi) }
        Ok(())
    }

    /// Replaces every pixel outside the inclusive `[lo, hi]` range with `replacement`.
    /// Returns `Err(Error::InvalidRange)` when `lo > hi`.
    pub fn hist_mask(&mut self, lo: u8, hi: u8, replacement: u8) -> Result<()> {
        if lo > hi {
            return Err(Error::InvalidRange { lo, hi });
        }
        unsafe {
            ffi::impro_img256_hist_mask(self.pointer.as_ptr(), lo, hi, replacement)
        }
        Ok(())
    }

    /// Equalises the grayscale histogram of this image in-place.
    pub fn hist_equalize(&mut self) {
        unsafe { ffi::impro_img256_hist_equalize(self.pointer.as_ptr()) }
    }

    /// Thresholds this grayscale image into an existing packed binary image.
    pub fn threshold(&self, destination: &mut ImgBw, threshold: u8) -> Result<()> {
        self.require_same_dimensions(destination.dimensions())?;
        unsafe {
            ffi::impro_img256_threshold(
                self.pointer.as_ptr(),
                destination.pointer.as_ptr(),
                threshold,
            );
        }
        Ok(())
    }

    /// Creates a packed binary image by thresholding this grayscale image.
    pub fn thresholded(&self, threshold: u8) -> Result<ImgBw> {
        let mut destination = ImgBw::new(self.cols(), self.rows())?;
        self.threshold(&mut destination, threshold)?;
        Ok(destination)
    }

    /// Builds a 256-bin histogram from this grayscale image.
    pub fn histogram_into(&self, destination: &mut Hist256) {
        unsafe { ffi::impro_img256_histogram(self.pointer.as_ptr(), destination.pointer.as_ptr()) }
    }

    /// Creates a 256-bin histogram from this grayscale image.
    pub fn histogram(&self) -> Result<Hist256> {
        let mut destination = Hist256::new()?;
        self.histogram_into(&mut destination);
        Ok(destination)
    }

    /// Applies `kernel` to this image and writes into `destination`.
    pub fn filter(&self, kernel: &Kernel256, destination: &mut Self) -> Result<()> {
        self.require_same_dimensions(destination.dimensions)?;
        if self.pointer == destination.pointer {
            return Err(Error::AliasingNotSupported("filter"));
        }

        unsafe {
            ffi::impro_filter(
                kernel.pointer.as_ptr(),
                self.pointer.as_ptr(),
                destination.pointer.as_ptr(),
            );
        }
        Ok(())
    }

    /// Creates a grayscale image by applying `kernel` to this image.
    pub fn filtered(&self, kernel: &Kernel256) -> Result<Self> {
        let mut destination = Self::new(self.cols(), self.rows())?;
        self.filter(kernel, &mut destination)?;
        Ok(destination)
    }

    /// Resamples this image into `destination` using `strategy`.
    pub fn resample_into(&self, strategy: Resampling, destination: &mut Self) -> Result<()> {
        if self.pointer == destination.pointer {
            return Err(Error::AliasingNotSupported("resample"));
        }
        unsafe {
            ffi::impro_img256_resample(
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
            ffi::impro_img256_resample_kernel(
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
            ffi::impro_img256_crop(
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

    pub(crate) fn from_owned_pointer(pointer: NonNull<ffi::Img256>) -> Self {
        let raw = unsafe { pointer.as_ref() };
        let dimensions = ImageDimensions::new(raw.cols, raw.rows);
        let image = Self {
            pointer,
            dimensions,
            count: raw.size,
        };
        image.assert_invariants();
        image
    }

    fn require_same_dimensions(&self, actual: ImageDimensions) -> Result<()> {
        if self.dimensions == actual {
            Ok(())
        } else {
            Err(Error::IncompatibleDimensions {
                expected: self.dimensions,
                actual,
            })
        }
    }

    fn assert_invariants(&self) {
        let raw = unsafe { self.pointer.as_ref() };
        assert_eq!(
            raw.cols, self.dimensions.cols,
            "Img256 column count must be immutable"
        );
        assert_eq!(
            raw.rows, self.dimensions.rows,
            "Img256 row count must be immutable"
        );
        assert_eq!(
            raw.size, self.count,
            "Img256 size field must be immutable while owned by Img256"
        );
        assert_eq!(
            self.count,
            self.dimensions.element_count(),
            "Img256 size must equal cols * rows"
        );
        assert!(
            !raw.pixels.is_null(),
            "Img256 pixel storage must be allocated"
        );
    }
}

impl Drop for Img256 {
    fn drop(&mut self) {
        unsafe { ffi::impro_img256_free(self.pointer.as_ptr()) }
    }
}

// The wrapper owns the allocation, and all mutating operations require `&mut self`.
unsafe impl Send for Img256 {}
// Shared access only exposes immutable slices or const-source C operations.
unsafe impl Sync for Img256 {}
