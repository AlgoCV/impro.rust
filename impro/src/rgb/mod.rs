//! Safe Rust wrapper for the packed 24-bit RGB image type `ImgRgb`.
//!
//! The only operation currently surfaced is `split_channels`, mirroring the
//! Zig core. Higher-level grayscale algorithms always run on `Img256` planes,
//! so converting to RGB is strictly a one-way decode step.

use std::slice;

use impro_ffi as ffi;
use std::ptr::NonNull;

use crate::{Error, ImageDimensions, Result, gv256::Img256};

/// One RGB pixel triplet exposed as a `u24`-equivalent `(r, g, b)` value.
/// Returned by `ImgRgb::pixel` and accepted by `ImgRgb::set_pixel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgb {
    /// Red channel.
    pub r: u8,
    /// Green channel.
    pub g: u8,
    /// Blue channel.
    pub b: u8,
}

/// Owned 24-bit RGB image backed by `ImgRgb` from the C API. The byte buffer
/// owned by this type is `len() * 3` bytes long (three interleaved channels per
/// pixel in R/G/B order). The C ABI re-uses the `size` field as the *pixel*
/// count (= `cols * rows`), matching the grayscale planes produced by
/// `split_channels` — never the byte count.
#[derive(Debug)]
pub struct ImgRgb {
    pointer: NonNull<ffi::ImgRgb>,
    dimensions: ImageDimensions,
    count: usize,
}

impl ImgRgb {
    /// Allocates a zero-initialised RGB image of `cols * rows` pixels.
    pub fn new(cols: u16, rows: u16) -> Result<Self> {
        let dimensions = ImageDimensions::new(cols, rows);
        if !dimensions.is_valid() {
            return Err(Error::InvalidDimensions(dimensions));
        }

        let pointer = NonNull::new(unsafe { ffi::impro_rgb_alloc(cols, rows) })
            .ok_or(Error::AllocationFailed("ImgRgb"))?;
        Ok(Self::from_owned_pointer(pointer))
    }

    /// Allocates an RGB image and copies `bytes` into row-major storage. The
    /// slice length must equal `cols * rows * 3`.
    pub fn from_bytes(cols: u16, rows: u16, bytes: &[u8]) -> Result<Self> {
        let mut image = Self::new(cols, rows)?;
        image.replace_bytes(bytes)?;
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

    /// Returns the number of pixels (`cols * rows`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count
    }

    /// Returns true when the image contains no pixels.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Returns a read-only view over the packed R/G/B byte buffer
    /// (`len() * 3` bytes).
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts(raw.pixels, self.count * 3) }
    }

    /// Returns a mutable view over the packed R/G/B byte buffer.
    #[must_use]
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts_mut(raw.pixels, self.count * 3) }
    }

    /// Replaces all bytes from a row-major slice of length `len() * 3`.
    pub fn replace_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        let expected = self.count * 3;
        if bytes.len() != expected {
            return Err(Error::InvalidElementCount {
                expected,
                actual: bytes.len(),
            });
        }
        self.bytes_mut().copy_from_slice(bytes);
        Ok(())
    }

    /// Reads the i-th pixel triplet.
    #[must_use]
    pub fn pixel(&self, i: usize) -> Rgb {
        assert!(i < self.count, "pixel index out of range");
        let bytes = self.bytes();
        Rgb {
            r: bytes[i * 3],
            g: bytes[i * 3 + 1],
            b: bytes[i * 3 + 2],
        }
    }

    /// Writes the i-th pixel triplet.
    pub fn set_pixel(&mut self, i: usize, value: Rgb) {
        assert!(i < self.count, "pixel index out of range");
        let bytes = self.bytes_mut();
        bytes[i * 3] = value.r;
        bytes[i * 3 + 1] = value.g;
        bytes[i * 3 + 2] = value.b;
    }

    /// Deinterleaves this image into three pre-allocated grayscale planes. The
    /// three destinations must share this image's dimensions and must be three
    /// distinct, non-aliasing images.
    pub fn split_channels(
        &self,
        dst_r: &mut Img256,
        dst_g: &mut Img256,
        dst_b: &mut Img256,
    ) -> Result<()> {
        self.require_same_dimensions(dst_r.dimensions())?;
        self.require_same_dimensions(dst_g.dimensions())?;
        self.require_same_dimensions(dst_b.dimensions())?;
        // The C API ignores aliased destinations; reject up front so callers
        // get a clear error instead of partial output.
        if dst_r.pointer == dst_g.pointer
            || dst_r.pointer == dst_b.pointer
            || dst_g.pointer == dst_b.pointer
        {
            return Err(Error::AliasingNotSupported("split_channels"));
        }
        unsafe {
            ffi::impro_rgb_split_channels(
                self.pointer.as_ptr(),
                dst_r.pointer.as_ptr(),
                dst_g.pointer.as_ptr(),
                dst_b.pointer.as_ptr(),
            )
        };
        Ok(())
    }

    /// Convenience wrapper around [`Self::split_channels`] that allocates the
    /// three destination planes.
    pub fn split(&self) -> Result<(Img256, Img256, Img256)> {
        let mut r = Img256::new(self.cols(), self.rows())?;
        let mut g = Img256::new(self.cols(), self.rows())?;
        let mut b = Img256::new(self.cols(), self.rows())?;
        self.split_channels(&mut r, &mut g, &mut b)?;
        Ok((r, g, b))
    }

    fn from_owned_pointer(pointer: NonNull<ffi::ImgRgb>) -> Self {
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
        assert_eq!(raw.cols, self.dimensions.cols, "ImgRgb column count must be immutable");
        assert_eq!(raw.rows, self.dimensions.rows, "ImgRgb row count must be immutable");
        assert_eq!(raw.size, self.count, "ImgRgb size field must be immutable while owned by ImgRgb");
        assert_eq!(self.count, self.dimensions.element_count(), "ImgRgb size must equal cols * rows");
        assert!(!raw.pixels.is_null(), "ImgRgb pixel storage must be allocated");
    }
}

impl Drop for ImgRgb {
    fn drop(&mut self) {
        unsafe { ffi::impro_rgb_free(self.pointer.as_ptr()) }
    }
}

// The wrapper owns the allocation, and every mutating operation requires `&mut self`.
unsafe impl Send for ImgRgb {}
// Shared access only exposes immutable slices or const-source C operations.
unsafe impl Sync for ImgRgb {}
