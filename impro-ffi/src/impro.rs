//! Raw Rust ABI for `include/impro.h`.

use crate::{Fft, Freq16, Freq256, Hist256, Img16, Img256, ImgBw, ImgRgb, ImproFeatures, impro_ca, impro_kernel, impro_shape};

/// Maximum custom grayscale kernel row count accepted by the C bridge.
pub const IMPRO_MAX_CUSTOM_KERNEL_ROWS: u32 = 16;
/// Maximum custom grayscale kernel column count accepted by the C bridge.
pub const IMPRO_MAX_CUSTOM_KERNEL_COLS: u32 = 16;
/// Maximum custom binary shape row count accepted by the C bridge.
pub const IMPRO_MAX_CUSTOM_SHAPE_ROWS: u32 = 16;
/// Maximum custom binary shape column count accepted by the C bridge.
pub const IMPRO_MAX_CUSTOM_SHAPE_COLS: u32 = 16;
/// Maximum custom nonlinear-kernel row count accepted by the C bridge.
pub const IMPRO_MAX_CUSTOM_NONLINEAR_ROWS: u32 = 9;
/// Maximum custom nonlinear-kernel column count accepted by the C bridge.
pub const IMPRO_MAX_CUSTOM_NONLINEAR_COLS: u32 = 9;

/// Nonlinear reducer selected by `impro_kernel_nonlinear_alloc`. Each variant
/// picks the lane-polymorphic reducer applied to the all-ones neighborhood of
/// the custom-dimension nonlinear kernel. `Median` requires the `rows * cols`
/// window to be odd; even-window requests are rejected with a NULL return.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImproNonlinearOp {
    /// Per-window maximum reducer.
    Max = 0,
    /// Per-window minimum reducer.
    Min = 1,
    /// Per-window arithmetic-average reducer.
    Avg = 2,
    /// Per-window harmonic-average reducer.
    HarmAvg = 3,
    /// Per-window geometric-average reducer.
    GeomAvg = 4,
    /// Per-window bitwise-AND reducer.
    And = 5,
    /// Per-window bitwise-OR reducer.
    Or = 6,
    /// Per-window bitwise-XOR reducer.
    Xor = 7,
    /// Per-window median reducer (odd-sized window only).
    Median = 8,
}

unsafe extern "C" {
    /// Allocates a grayscale image.
    pub fn impro_img256_alloc(cols: u16, rows: u16) -> *mut Img256;
    /// Frees a grayscale image allocated by `impro_img256_alloc`.
    pub fn impro_img256_free(img: *mut Img256);
    /// Allocates a frequency-domain image.
    pub fn impro_freq256_alloc(cols: u16, rows: u16) -> *mut Freq256;
    /// Frees a frequency-domain image allocated by `impro_freq256_alloc`.
    pub fn impro_freq256_free(freq: *mut Freq256);
    /// Allocates an FFT scratch + twiddle workspace.
    pub fn impro_fft_alloc(cols: u16, rows: u16) -> *mut Fft;
    /// Frees an FFT workspace allocated by `impro_fft_alloc`.
    pub fn impro_fft_free(work: *mut Fft);
    /// Allocates a packed 4-bit grayscale image.
    pub fn impro_img16_alloc(cols: u16, rows: u16) -> *mut Img16;
    /// Frees a packed 4-bit grayscale image allocated by `impro_img16_alloc`.
    pub fn impro_img16_free(img: *mut Img16);
    /// Allocates a frequency-domain image for packed 4-bit grayscale input.
    pub fn impro_freq16_alloc(cols: u16, rows: u16) -> *mut Freq16;
    /// Frees a 4-bit frequency-domain image allocated by `impro_freq16_alloc`.
    pub fn impro_freq16_free(freq: *mut Freq16);

    /// Allocates a packed binary image.
    pub fn impro_bw_alloc(cols: u16, rows: u16) -> *mut ImgBw;
    /// Frees a packed binary image allocated by `impro_bw_alloc`.
    pub fn impro_bw_free(img: *mut ImgBw);

    /// Allocates a packed 24-bit RGB image.
    pub fn impro_rgb_alloc(cols: u16, rows: u16) -> *mut ImgRgb;
    /// Frees a packed 24-bit RGB image allocated by `impro_rgb_alloc`.
    pub fn impro_rgb_free(img: *mut ImgRgb);
    /// Deinterleaves an `ImgRgb` into three pre-allocated grayscale planes
    /// (red, green, blue). All four images must share the same dimensions
    /// and reside in distinct pixel buffers.
    pub fn impro_rgb_split_channels(
        src: *const ImgRgb,
        dst_r: *mut Img256,
        dst_g: *mut Img256,
        dst_b: *mut Img256,
    );

    /// Thresholds grayscale pixels into packed binary bits.
    pub fn impro_img256_threshold(src: *const Img256, dst: *mut ImgBw, threshold: u8);
    /// Builds a 256-bin histogram from grayscale pixels.
    pub fn impro_img256_histogram(src: *const Img256, dst: *mut Hist256);
    /// Computes a fixed-point 2D FFT using a caller-provided `Fft` workspace.
    pub fn impro_fft_forward(work: *mut Fft, dst: *mut Freq256, src: *const Img256);
    /// Reconstructs grayscale pixels from a fixed-point spectrum using a
    /// caller-provided `Fft` workspace (cleared on entry).
    pub fn impro_fft_inverse(work: *mut Fft, dst: *mut Img256, src: *const Freq256);
    /// Quantizes 8-bit grayscale pixels into packed 4-bit grayscale pixels.
    pub fn impro_img16_from_gray(src: *const Img256, dst: *mut Img16);
    /// Expands packed 4-bit grayscale pixels into 8-bit grayscale pixels.
    pub fn impro_img16_to_gray(src: *const Img16, dst: *mut Img256);
    /// Thresholds packed 4-bit grayscale pixels into packed binary bits.
    pub fn impro_img16_threshold(src: *const Img16, dst: *mut ImgBw, threshold: u8);
    /// Computes a fixed-point 2D FFT for packed 4-bit grayscale input.
    pub fn impro_freq16_fft(dst: *mut Freq16, src: *const Img16);
    /// Reconstructs packed 4-bit grayscale pixels from a fixed-point spectrum.
    pub fn impro_img16_inverse_fft(dst: *mut Img16, src: *const Freq16);

    /// Applies saturating grayscale addition.
    pub fn impro_img256_add_saturate(dst: *mut Img256, src: *const Img256);
    /// Applies wrapping grayscale addition.
    pub fn impro_img256_add_wrap(dst: *mut Img256, src: *const Img256);
    /// Applies saturating grayscale subtraction.
    pub fn impro_img256_diff_saturate(dst: *mut Img256, src: *const Img256);
    /// Applies wrapping grayscale subtraction.
    pub fn impro_img256_diff_wrap(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale arithmetic average.
    pub fn impro_img256_avg(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale minimum.
    pub fn impro_img256_min(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale maximum.
    pub fn impro_img256_max(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale harmonic average.
    pub fn impro_img256_harm_avg(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale geometric average.
    pub fn impro_img256_geom_avg(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale bitwise AND.
    pub fn impro_img256_and(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale bitwise OR.
    pub fn impro_img256_or(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale bitwise XOR.
    pub fn impro_img256_xor(dst: *mut Img256, src: *const Img256);
    /// Applies grayscale bitwise NOT.
    pub fn impro_img256_not(dst: *mut Img256);

    /// Applies saturating packed 4-bit grayscale addition.
    pub fn impro_img16_add_saturate(dst: *mut Img16, src: *const Img16);
    /// Applies wrapping packed 4-bit grayscale addition.
    pub fn impro_img16_add_wrap(dst: *mut Img16, src: *const Img16);
    /// Applies saturating packed 4-bit grayscale subtraction.
    pub fn impro_img16_diff_saturate(dst: *mut Img16, src: *const Img16);
    /// Applies wrapping packed 4-bit grayscale subtraction.
    pub fn impro_img16_diff_wrap(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale arithmetic average.
    pub fn impro_img16_avg(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale minimum.
    pub fn impro_img16_min(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale maximum.
    pub fn impro_img16_max(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale harmonic average.
    pub fn impro_img16_harm_avg(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale geometric average.
    pub fn impro_img16_geom_avg(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale bitwise AND.
    pub fn impro_img16_and(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale bitwise OR.
    pub fn impro_img16_or(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale bitwise XOR.
    pub fn impro_img16_xor(dst: *mut Img16, src: *const Img16);
    /// Applies packed 4-bit grayscale bitwise NOT.
    pub fn impro_img16_not(dst: *mut Img16);
    /// Linearly stretches the `[lo, hi]` intensity range onto the full `0..=255` diapason.
    pub fn impro_img256_hist_scale(dst: *mut Img256, lo: u8, hi: u8);
    /// Replaces every pixel outside the inclusive `[lo, hi]` range with `replacement`.
    pub fn impro_img256_hist_mask(dst: *mut Img256, lo: u8, hi: u8, replacement: u8);
    /// Equalises the grayscale histogram of this image in-place.
    pub fn impro_img256_hist_equalize(dst: *mut Img256);

    /// Allocates a fixed 256-bin histogram.
    pub fn impro_hist_alloc() -> *mut Hist256;
    /// Frees a histogram allocated by `impro_hist_alloc`.
    pub fn impro_hist_free(hist: *mut Hist256);
    /// Clears histogram size and counts.
    pub fn impro_hist_clear(hist: *mut Hist256);
    /// Returns the histogram source size.
    pub fn impro_hist_size(hist: *const Hist256) -> u32;
    /// Returns one histogram bin count.
    pub fn impro_hist_bin(hist: *const Hist256, bin: u8) -> u32;
    /// Copies all histogram bin counts into `dst`.
    pub fn impro_hist_copy_counts(hist: *const Hist256, dst: *mut u32);
    /// Applies saturating histogram addition.
    pub fn impro_hist_add_saturate(dst: *mut Hist256, src: *const Hist256);
    /// Applies saturating histogram subtraction.
    pub fn impro_hist_diff_saturate(dst: *mut Hist256, src: *const Hist256);
    /// Applies histogram bitwise AND.
    pub fn impro_hist_and(dst: *mut Hist256, src: *const Hist256);
    /// Applies histogram bitwise OR.
    pub fn impro_hist_or(dst: *mut Hist256, src: *const Hist256);
    /// Applies histogram bitwise XOR.
    pub fn impro_hist_xor(dst: *mut Hist256, src: *const Hist256);
    /// Applies histogram bitwise NOT.
    pub fn impro_hist_not(dst: *mut Hist256);
    /// Allocates a signed histogram cellular-automation kernel.
    pub fn impro_ca_alloc(width: u16, weights: *const i16, denominator: u32) -> *mut impro_ca;
    /// Frees a histogram cellular-automation kernel.
    pub fn impro_ca_free(ca: *mut impro_ca);
    /// Applies a histogram cellular-automation kernel.
    pub fn impro_hist_convolve(ca: *const impro_ca, src: *const Hist256, dst: *mut Hist256);

    /// Expands a packed binary image into 8-bit grayscale (one bits -> 255).
    pub fn impro_bw_to_gray(src: *const ImgBw, dst: *mut Img256);
    /// Applies binary skeletonization (thinning).
    pub fn impro_bw_skeletonize(src: *const ImgBw, dst: *mut ImgBw);
    /// Applies packed binary AND.
    pub fn impro_bw_and(dst: *mut ImgBw, src: *const ImgBw);
    /// Applies packed binary OR.
    pub fn impro_bw_or(dst: *mut ImgBw, src: *const ImgBw);
    /// Applies packed binary XOR.
    pub fn impro_bw_xor(dst: *mut ImgBw, src: *const ImgBw);
    /// Applies packed binary NOT.
    pub fn impro_bw_not(dst: *mut ImgBw);
    /// Labels packed binary connected components into a grayscale image.
    pub fn impro_bw_segment(src: *const ImgBw, dst: *mut Img256, square_connection: u8);
    /// Labels four-neighbor packed binary connected components into a grayscale image.
    pub fn impro_bw_segment4(src: *const ImgBw, dst: *mut Img256);
    /// Labels eight-neighbor packed binary connected components into a grayscale image.
    pub fn impro_bw_segment8(src: *const ImgBw, dst: *mut Img256);
    /// Extracts per-component features from a segmented `Img256`. Returns 1 on
    /// success and 0 on allocation failure or invalid input.
    pub fn impro_bw_measure(
        seg: *const Img256,
        square_connection: u8,
        out: *mut ImproFeatures,
    ) -> u8;
    /// Fills packed binary foreground holes.
    pub fn impro_bw_fill_holes(src: *const ImgBw, dst: *mut ImgBw, square_connection: u8);
    /// Fills four-neighbor packed binary foreground holes.
    pub fn impro_bw_fill_holes4(src: *const ImgBw, dst: *mut ImgBw);
    /// Fills eight-neighbor packed binary foreground holes.
    pub fn impro_bw_fill_holes8(src: *const ImgBw, dst: *mut ImgBw);
    /// Applies packed binary erosion.
    pub fn impro_bw_erode(dst: *mut ImgBw, src: *const ImgBw, shape: *const impro_shape);
    /// Applies packed binary dilation.
    pub fn impro_bw_dilate(dst: *mut ImgBw, src: *const ImgBw, shape: *const impro_shape);

    /// Frees a binary morphology shape.
    pub fn impro_shape_free(shape: *mut impro_shape);
    /// Allocates a custom packed binary morphology shape.
    pub fn impro_shape_alloc(rows: u8, cols: u8, mask: *const u32) -> *mut impro_shape;

    /// Applies a grayscale filter kernel.
    pub fn impro_filter(kernel: *const impro_kernel, src: *const Img256, dst: *mut Img256);
    /// Applies a unified grayscale filter kernel to a packed 4-bit image.
    pub fn impro_filter16(kernel: *const impro_kernel, src: *const Img16, dst: *mut Img16);

    /// Resamples an 8-bit image to the target dimensions using a classic interpolation strategy.
    pub fn impro_img256_resample(src: *const Img256, dst: *mut Img256, strategy: u8);
    /// Resamples an 8-bit image to the target dimensions using a unit-sum kernel.
    pub fn impro_img256_resample_kernel(kernel: *const impro_kernel, src: *const Img256, dst: *mut Img256);
    /// Crops or pads an 8-bit image to a destination canvas.
    pub fn impro_img256_crop(src: *const Img256, dst: *mut Img256, off_x: i32, off_y: i32, fill: u8);

    /// Resamples a 16-bit image to the target dimensions using a classic interpolation strategy.
    pub fn impro_img16_resample(src: *const Img16, dst: *mut Img16, strategy: u8);
    /// Resamples a 16-bit image to the target dimensions using a unit-sum kernel.
    pub fn impro_img16_resample_kernel(kernel: *const impro_kernel, src: *const Img16, dst: *mut Img16);
    /// Crops or pads a 16-bit image to a destination canvas.
    pub fn impro_img16_crop(src: *const Img16, dst: *mut Img16, off_x: i32, off_y: i32, fill: u8);
    /// Frees a grayscale filter kernel.
    pub fn impro_kernel_free(kernel: *mut impro_kernel);

    /// Allocates a custom signed zero-sum grayscale kernel.
    pub fn impro_kernel_zero_alloc(rows: u8, cols: u8, weights: *const i8) -> *mut impro_kernel;
    /// Allocates a custom unsigned unit-sum grayscale kernel.
    pub fn impro_kernel_unit_alloc(
        rows: u8,
        cols: u8,
        weights: *const u8,
        denominator: u32,
    ) -> *mut impro_kernel;
    /// Allocates a custom-dimension nonlinear box kernel applying `op` to every
    /// `rows x cols` neighborhood (all taps active). Returns NULL on
    /// zero/oversized dimensions, on an unknown `op`, or on a `Median` request
    /// with an even-sized window.
    pub fn impro_kernel_nonlinear_alloc(
        rows: u8,
        cols: u8,
        op: ImproNonlinearOp,
    ) -> *mut impro_kernel;
    /// Allocates a custom-shape nonlinear kernel from a row-major 0/1 shape
    /// mask of length `rows * cols`. Only `Max`/`Min`/`And`/`Or`/`Xor` ops are
    /// supported; `Avg`/`HarmAvg`/`GeomAvg`/`Median` return NULL because their
    /// reducers are not invariant under per-tap identity masking. Also returns
    /// NULL on zero/oversized dimensions, an all-zero shape, or weights
    /// outside `{0, 1}`.
    pub fn impro_kernel_nonlinear_custom_alloc(
        rows: u8,
        cols: u8,
        shape: *const u8,
        op: ImproNonlinearOp,
    ) -> *mut impro_kernel;
}
