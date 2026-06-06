//! Raw Rust layouts for `include/impro_types.h`.

use std::marker::{PhantomData, PhantomPinned};

/// Opaque C wrapper around a grayscale filter kernel.
#[repr(C)]
pub struct impro_kernel {
    _private: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque C wrapper around a histogram cellular-automation kernel.
#[repr(C)]
pub struct impro_ca {
    _private: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Opaque C wrapper around a binary morphology shape.
#[repr(C)]
pub struct impro_shape {
    _private: [u8; 0],
    _marker: PhantomData<(*mut u8, PhantomPinned)>,
}

/// Two-dimensional 8-bit grayscale image from `impro_types.h`.
#[repr(C)]
#[derive(Debug)]
pub struct Img256 {
    /// Number of columns.
    pub cols: u16,
    /// Number of rows.
    pub rows: u16,
    /// Number of pixels in row-major storage.
    pub size: usize,
    /// Owned pixel buffer.
    pub pixels: *mut u8,
}

/// Fixed-point frequency image from `impro_types.h`. `orig_cols` / `orig_rows`
/// record the dimensions of the source image that produced this spectrum.
#[repr(C)]
#[derive(Debug)]
pub struct Freq256 {
    /// Number of columns.
    pub cols: u16,
    /// Number of rows.
    pub rows: u16,
    /// Source image columns captured by the most recent forward transform.
    pub orig_cols: u16,
    /// Source image rows captured by the most recent forward transform.
    pub orig_rows: u16,
    /// Number of complex coefficients.
    pub size: usize,
    /// Owned real coefficient buffer.
    pub real: *mut i32,
    /// Owned imaginary coefficient buffer.
    pub imag: *mut i32,
}

/// Scratch + precomputed twiddle workspace shared by `Freq256` forward and
/// inverse transforms (`impro_types.h::Fft`). Allocated once for a given
/// `cols x rows` via `impro_fft_alloc`; scratch planes are cleared on entry
/// to every transform so the same workspace serves both directions.
#[repr(C)]
#[derive(Debug)]
pub struct Fft {
    /// Number of columns.
    pub cols: u16,
    /// Number of rows.
    pub rows: u16,
    /// Number of complex coefficients (`cols * rows`).
    pub size: usize,
    /// Owned real scratch buffer used by forward and inverse transforms.
    pub scratch_real: *mut i32,
    /// Owned imaginary scratch buffer used by forward and inverse transforms.
    pub scratch_imag: *mut i32,
    /// Forward-FFT twiddle table real part for the column-length pass.
    pub tw_cols_r: *mut i32,
    /// Forward-FFT twiddle table imaginary part for the column-length pass.
    pub tw_cols_i: *mut i32,
    /// Forward-FFT twiddle table real part for the row-length pass.
    pub tw_rows_r: *mut i32,
    /// Forward-FFT twiddle table imaginary part for the row-length pass.
    pub tw_rows_i: *mut i32,
}

/// Packed 4-bit grayscale image from `impro_types.h`.
#[repr(C)]
#[derive(Debug)]
pub struct Img16 {
    /// Number of columns.
    pub cols: u16,
    /// Number of rows.
    pub rows: u16,
    /// Number of pixels in row-major storage.
    pub size: usize,
    /// Number of packed bytes in `pixels`.
    pub byte_count: usize,
    /// Owned packed pixel buffer, two 4-bit pixels per byte.
    pub pixels: *mut u8,
}

/// Fixed-point frequency image for packed 4-bit grayscale input from `impro_types.h`.
#[repr(C)]
#[derive(Debug)]
pub struct Freq16 {
    /// Number of columns.
    pub cols: u16,
    /// Number of rows.
    pub rows: u16,
    /// Number of complex coefficients.
    pub size: usize,
    /// Owned real coefficient buffer.
    pub real: *mut i32,
    /// Owned imaginary coefficient buffer.
    pub imag: *mut i32,
    /// Owned real scratch buffer for inverse transforms.
    pub scratch_real: *mut i32,
    /// Owned imaginary scratch buffer for inverse transforms.
    pub scratch_imag: *mut i32,
    /// Forward-FFT twiddle table real part for the column-length pass.
    pub tw_cols_r: *mut i32,
    /// Forward-FFT twiddle table imaginary part for the column-length pass.
    pub tw_cols_i: *mut i32,
    /// Forward-FFT twiddle table real part for the row-length pass.
    pub tw_rows_r: *mut i32,
    /// Forward-FFT twiddle table imaginary part for the row-length pass.
    pub tw_rows_i: *mut i32,
}

/// Packed 24-bit RGB image from `impro_types.h` (three interleaved bytes per pixel).
#[repr(C)]
#[derive(Debug)]
pub struct ImgRgb {
    /// Number of columns.
    pub cols: u16,
    /// Number of rows.
    pub rows: u16,
    /// Number of pixels in row-major storage. The pixel buffer length is `size * 3` bytes.
    pub size: usize,
    /// Owned packed R/G/B byte buffer, three bytes per pixel.
    pub pixels: *mut u8,
}

/// Packed binary image from `impro_types.h`.
#[repr(C)]
#[derive(Debug)]
pub struct ImgBw {
    /// Number of columns.
    pub cols: u16,
    /// Number of rows.
    pub rows: u16,
    /// Number of 32-bit words per row.
    pub stride: u16,
    /// Total number of 32-bit words in `pixels`.
    pub total_words: u32,
    /// Owned packed word buffer.
    pub pixels: *mut u32,
}

/// Fixed 256-bin grayscale histogram from `impro_types.h`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hist256 {
    /// Number of source pixels represented by the histogram.
    pub size: u32,
    /// Bin counts for pixel values `0..=255`.
    pub counts: [u32; 256],
}

/// Per-component descriptor from `impro_types.h`, emitted by `impro_bw_measure`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ImproFeature {
    /// Minimum column coordinate of the component bbox.
    pub x_min: u16,
    /// Minimum row coordinate of the component bbox.
    pub y_min: u16,
    /// Maximum column coordinate of the component bbox.
    pub x_max: u16,
    /// Maximum row coordinate of the component bbox.
    pub y_max: u16,
    /// Number of foreground pixels in the component.
    pub area: u32,
    /// 4-neighbour boundary count (out-of-image neighbours count as background).
    pub perimeter: u32,
    /// Σ x over the component's pixels — divide by `area` for the centroid.
    pub sum_x: u32,
    /// Σ y over the component's pixels — divide by `area` for the centroid.
    pub sum_y: u32,
    /// Number of background connected components strictly inside the bbox.
    pub holes: u16,
    /// Number of disjoint sub-components sharing the same label.
    pub parts: u16,
}

/// Fixed-capacity result of `impro_bw_measure` from `impro_types.h`. `items[0]`
/// is reserved for background; `items[1..=count]` are the populated features.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ImproFeatures {
    /// Number of populated entries in `items`.
    pub count: u8,
    /// Per-label descriptors; index 0 is background and always zeroed.
    pub items: [ImproFeature; 256],
}

impl Default for ImproFeatures {
    fn default() -> Self {
        Self { count: 0, items: [ImproFeature::default(); 256] }
    }
}
