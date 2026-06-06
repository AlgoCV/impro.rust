//! Packed binary image processing wrappers.

use std::slice;

use impro_ffi as ffi;
use std::ptr::NonNull;

use crate::{
    Error, ImageDimensions, Result,
    gv256::Img256,
};

/// In-place packed binary image operations exposed by the C API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperation {
    /// Per-word bitwise AND.
    And,
    /// Per-word bitwise OR.
    Or,
    /// Per-word bitwise XOR.
    Xor,
}

impl BinaryOperation {
    /// All packed binary operations supported by the C API.
    pub const ALL: [Self; 3] = [Self::And, Self::Or, Self::Xor];

    fn apply(self, dst: *mut ffi::ImgBw, src: *const ffi::ImgBw) {
        unsafe {
            match self {
                Self::And => ffi::impro_bw_and(dst, src),
                Self::Or => ffi::impro_bw_or(dst, src),
                Self::Xor => ffi::impro_bw_xor(dst, src),
            }
        }
    }
}

/// Pixel adjacency used by binary connected-component segmentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegConn {
    /// Four-neighbor adjacency.
    Cross,
    /// Eight-neighbor adjacency.
    Square,
}

impl SegConn {
    /// All binary segmentation connectivity modes supported by the C API.
    pub const ALL: [Self; 2] = [Self::Cross, Self::Square];

    unsafe fn apply(self, src: *const ffi::ImgBw, dst: *mut ffi::Img256) {
        unsafe {
            match self {
                Self::Cross => ffi::impro_bw_segment4(src, dst),
                Self::Square => ffi::impro_bw_segment8(src, dst),
            }
        }
    }
}

/// Owned packed one-bit image backed by `ImgBw` from the C API.
#[derive(Debug)]
pub struct ImgBw {
    pub(crate) pointer: NonNull<ffi::ImgBw>,
    dimensions: ImageDimensions,
    stride: u16,
    word_count: usize,
}

impl ImgBw {
    /// Allocates a zero-initialized packed binary image.
    pub fn new(cols: u16, rows: u16) -> Result<Self> {
        let dimensions = ImageDimensions::new(cols, rows);
        if !dimensions.is_valid() {
            return Err(Error::InvalidDimensions(dimensions));
        }

        let pointer = NonNull::new(unsafe { ffi::impro_bw_alloc(cols, rows) })
            .ok_or(Error::AllocationFailed("ImgBw"))?;
        let raw = unsafe { pointer.as_ref() };
        let image = Self {
            pointer,
            dimensions: ImageDimensions::new(raw.cols, raw.rows),
            stride: raw.stride,
            word_count: raw.total_words as usize,
        };
        image.assert_invariants();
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

    /// Returns the number of 32-bit words per row.
    #[must_use]
    pub const fn stride(&self) -> u16 {
        self.stride
    }

    /// Returns the total number of 32-bit storage words.
    #[must_use]
    pub const fn word_count(&self) -> usize {
        self.word_count
    }

    /// Gives read-only access to the packed word buffer.
    #[must_use]
    pub fn words(&self) -> &[u32] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts(raw.pixels, self.word_count) }
    }

    /// Gives mutable access to the packed word buffer.
    #[must_use]
    pub fn words_mut(&mut self) -> &mut [u32] {
        self.assert_invariants();
        let raw = unsafe { self.pointer.as_ref() };
        unsafe { slice::from_raw_parts_mut(raw.pixels, self.word_count) }
    }

    /// Copies all packed storage words into a Rust vector.
    #[must_use]
    pub fn read_words(&self) -> Vec<u32> {
        self.words().to_vec()
    }

    /// Replaces all packed storage words from a slice.
    pub fn replace_words(&mut self, words: &[u32]) -> Result<()> {
        if words.len() != self.word_count {
            return Err(Error::InvalidElementCount {
                expected: self.word_count,
                actual: words.len(),
            });
        }

        self.words_mut().copy_from_slice(words);
        Ok(())
    }

    /// Reads a single unpacked bit.
    pub fn bit(&self, row: u16, col: u16) -> Result<bool> {
        self.require_in_bounds(row, col)?;
        let word = self.words()[self.word_index(row, col)];
        Ok((word & Self::bit_mask(col)) != 0)
    }

    /// Writes a single unpacked bit.
    pub fn set_bit(&mut self, row: u16, col: u16, value: bool) -> Result<()> {
        self.require_in_bounds(row, col)?;
        let index = self.word_index(row, col);
        let mask = Self::bit_mask(col);
        let fill = 0u32.wrapping_sub(u32::from(value));
        let word = &mut self.words_mut()[index];
        *word = (*word & !mask) | (fill & mask);
        Ok(())
    }


    /// Applies an in-place packed binary operation using `source`.
    pub fn apply(&mut self, operation: BinaryOperation, source: &Self) -> Result<()> {
        self.require_same_dimensions(source.dimensions)?;
        operation.apply(self.pointer.as_ptr(), source.pointer.as_ptr());
        Ok(())
    }

    /// Applies bitwise NOT in place and clears row padding bits.
    pub fn invert(&mut self) {
        unsafe { ffi::impro_bw_not(self.pointer.as_ptr()) }
    }

    /// Expands this packed binary image into the 8-bit grayscale `destination`.
    ///
    /// Each set bit becomes byte `255`, each cleared bit becomes byte `0`.
    pub fn to_img256_into(&self, destination: &mut Img256) -> Result<()> {
        self.require_same_dimensions(destination.dimensions())?;
        unsafe { ffi::impro_bw_to_gray(self.pointer.as_ptr(), destination.pointer.as_ptr()) };
        Ok(())
    }

    /// Creates a new 8-bit grayscale image by expanding this packed binary image.
    pub fn to_gray(&self) -> Result<Img256> {
        let mut destination = Img256::new(self.cols(), self.rows())?;
        self.to_img256_into(&mut destination)?;
        Ok(destination)
    }

    /// Labels connected foreground components into `destination`.
    pub fn segment_into(&self, destination: &mut Img256, connection: SegConn) -> Result<()> {
        self.require_same_dimensions(destination.dimensions())?;
        unsafe {
            connection.apply(self.pointer.as_ptr(), destination.pointer.as_ptr());
        }
        Ok(())
    }

    /// Creates a grayscale label image from binary connected components.
    pub fn segmented(&self, connection: SegConn) -> Result<Img256> {
        let mut destination = Img256::new(self.cols(), self.rows())?;
        self.segment_into(&mut destination, connection)?;
        Ok(destination)
    }

    /// Fills holes in foreground components from `source` into this image.
    pub fn fill_holes_from(&mut self, source: &Self, connection: SegConn) -> Result<()> {
        self.require_same_dimensions(source.dimensions)?;
        unsafe {
            match connection {
                SegConn::Cross => {
                    ffi::impro_bw_fill_holes4(source.pointer.as_ptr(), self.pointer.as_ptr())
                }
                SegConn::Square => {
                    ffi::impro_bw_fill_holes8(source.pointer.as_ptr(), self.pointer.as_ptr())
                }
            }
        }
        Ok(())
    }

    /// Creates a binary image by filling holes in this image.
    pub fn filled_holes(&self, connection: SegConn) -> Result<Self> {
        let mut destination = Self::new(self.cols(), self.rows())?;
        destination.fill_holes_from(self, connection)?;
        Ok(destination)
    }

    /// Applies binary erosion from `source` into this image.
    pub fn erode_from(&mut self, source: &Self, shape: &ShapeBw) -> Result<()> {
        self.apply_morphology("erosion", source, shape, ffi::impro_bw_erode)
    }

    /// Applies binary dilation from `source` into this image.
    pub fn dilate_from(&mut self, source: &Self, shape: &ShapeBw) -> Result<()> {
        self.apply_morphology("dilation", source, shape, ffi::impro_bw_dilate)
    }

    /// Creates a binary image by eroding this image with `shape`.
    pub fn eroded(&self, shape: &ShapeBw) -> Result<Self> {
        let mut destination = Self::new(self.cols(), self.rows())?;
        destination.erode_from(self, shape)?;
        Ok(destination)
    }

    /// Creates a binary image by dilating this image with `shape`.
    pub fn dilated(&self, shape: &ShapeBw) -> Result<Self> {
        let mut destination = Self::new(self.cols(), self.rows())?;
        destination.dilate_from(self, shape)?;
        Ok(destination)
    }

    /// Applies binary skeletonization (thinning) from `source` into this image.
    pub fn skeletonize_from(&mut self, source: &Self) -> Result<()> {
        self.require_same_dimensions(source.dimensions)?;
        unsafe { ffi::impro_bw_skeletonize(source.pointer.as_ptr(), self.pointer.as_ptr()) };
        Ok(())
    }

    /// Creates a binary image by skeletonizing this image.
    pub fn skeletonized(&self) -> Result<Self> {
        let mut destination = Self::new(self.cols(), self.rows())?;
        destination.skeletonize_from(self)?;
        Ok(destination)
    }

    fn apply_morphology(
        &mut self,
        operation: &'static str,
        source: &Self,
        shape: &ShapeBw,
        function: unsafe extern "C" fn(*mut ffi::ImgBw, *const ffi::ImgBw, *const ffi::impro_shape),
    ) -> Result<()> {
        self.require_same_dimensions(source.dimensions)?;
        if self.pointer == source.pointer {
            return Err(Error::AliasingNotSupported(operation));
        }

        unsafe {
            function(
                self.pointer.as_ptr(),
                source.pointer.as_ptr(),
                shape.pointer.as_ptr(),
            )
        }
        Ok(())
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

    fn require_in_bounds(&self, row: u16, col: u16) -> Result<()> {
        if row < self.rows() && col < self.cols() {
            Ok(())
        } else {
            Err(Error::IndexOutOfBounds {
                row,
                col,
                dimensions: self.dimensions,
            })
        }
    }

    fn word_index(&self, row: u16, col: u16) -> usize {
        usize::from(row) * usize::from(self.stride) + usize::from(col >> 5)
    }

    const fn bit_mask(col: u16) -> u32 {
        1u32 << ((col & 31) as u32)
    }

    fn assert_invariants(&self) {
        let raw = unsafe { self.pointer.as_ref() };
        assert_eq!(
            raw.cols, self.dimensions.cols,
            "ImgBw column count must be immutable"
        );
        assert_eq!(
            raw.rows, self.dimensions.rows,
            "ImgBw row count must be immutable"
        );
        assert_eq!(raw.stride, self.stride, "ImgBw stride must be immutable");
        assert_eq!(
            raw.total_words as usize, self.word_count,
            "ImgBw word count must be immutable"
        );
        assert_eq!(
            self.word_count,
            usize::from(self.stride) * usize::from(self.rows()),
            "ImgBw total words must equal stride * rows"
        );
        assert!(
            !raw.pixels.is_null(),
            "ImgBw word storage must be allocated"
        );
    }
}

impl Drop for ImgBw {
    fn drop(&mut self) {
        unsafe { ffi::impro_bw_free(self.pointer.as_ptr()) }
    }
}

// The wrapper owns the allocation, and all mutating operations require `&mut self`.
unsafe impl Send for ImgBw {}
// Shared access only exposes immutable word slices or const-source C operations.
unsafe impl Sync for ImgBw {}

/// Per-component descriptor returned by [`measure`]. Mirrors the C
/// `ImproFeature` layout (`include/impro_types.h`).
pub type Feature = ffi::ImproFeature;

/// Fixed-capacity result of [`measure`]. Mirrors `ImproFeatures`.
pub type Features = ffi::ImproFeatures;

/// Computes per-component features for the segmented image `seg`.
///
/// `seg` must be a valid label image (background = `0`, labels `1..=255`)
/// such as the one produced by [`ImgBw::segmented`]. `connection` selects
/// the adjacency used during segmentation; the dual connectivity is used
/// internally to flood the background for hole counting.
pub fn measure(seg: &Img256, connection: SegConn) -> Result<Features> {
    let mut out = Features { count: 0, items: [Feature::default(); 256] };
    let conn: u8 = match connection {
        SegConn::Cross => 0,
        SegConn::Square => 1,
    };
    // Safety: `seg.pointer` is a valid, owning pointer to a `ffi::Img256`,
    // and `out` is exclusively borrowed for the duration of the call.
    let ok = unsafe { ffi::impro_bw_measure(seg.pointer.as_ptr(), conn, &mut out) };
    if ok == 0 {
        return Err(Error::AllocationFailed("Features"));
    }
    Ok(out)
}

/// Owned binary morphology shape backed by the opaque C API type.
#[derive(Debug)]
pub struct ShapeBw {
    pointer: NonNull<ffi::impro_shape>,
}

impl ShapeBw {
    /// Maximum row count supported for custom `ShapeBw` objects in the C bridge.
    pub const MAX_CUSTOM_ROWS: u8 = ffi::IMPRO_MAX_CUSTOM_SHAPE_ROWS as u8;
    /// Maximum column count supported for custom `ShapeBw` objects in the C bridge.
    pub const MAX_CUSTOM_COLS: u8 = ffi::IMPRO_MAX_CUSTOM_SHAPE_COLS as u8;

    /// Allocates a custom packed binary morphology `ShapeBw`.
    pub fn custom(rows: u8, cols: u8, mask_words: &[u32]) -> Result<Self> {
        let expected = Self::validate_custom_dimensions(rows, cols)?;
        if mask_words.len() != expected {
            return Err(Error::InvalidElementCount {
                expected,
                actual: mask_words.len(),
            });
        }

        let pointer =
            NonNull::new(unsafe { ffi::impro_shape_alloc(rows, cols, mask_words.as_ptr()) })
                .ok_or(Error::AllocationFailed("ShapeBw"))?;
        Ok(Self { pointer })
    }

    fn validate_custom_dimensions(rows: u8, cols: u8) -> Result<usize> {
        if rows == 0 || rows > Self::MAX_CUSTOM_ROWS {
            return Err(Error::InvalidShape("rows must be in 1..=16"));
        }
        if cols == 0 || cols > Self::MAX_CUSTOM_COLS {
            return Err(Error::InvalidShape("cols must be in 1..=16"));
        }
        Ok(usize::from(rows) * usize::from((cols + 31) >> 5))
    }
}

impl Drop for ShapeBw {
    fn drop(&mut self) {
        unsafe { ffi::impro_shape_free(self.pointer.as_ptr()) }
    }
}

// Shape objects are immutable after construction and owned by this wrapper.
unsafe impl Send for ShapeBw {}
// Shape objects are immutable after construction and used through const C pointers.
unsafe impl Sync for ShapeBw {}
