//! Raw ABI bindings for the checked-in ImPro C headers.
//!
//! This crate intentionally exposes C-shaped names and raw pointers. Use the
//! `impro` crate for ownership, validation, and safe Rust slices.

#![allow(non_camel_case_types)]

pub mod impro;
pub mod types;

pub use impro::*;
pub use types::*;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn c_type_layouts_are_c_compatible() {
        assert_eq!(offset_of!(Img256, cols), 0);
        assert_eq!(offset_of!(Img256, rows), 2);
        assert_eq!(align_of::<Img256>(), align_of::<usize>());
        assert_eq!(offset_of!(Freq256, cols), 0);
        assert_eq!(offset_of!(Freq256, rows), 2);
        assert_eq!(offset_of!(Freq256, orig_cols), 4);
        assert_eq!(offset_of!(Freq256, orig_rows), 6);
        // Header has 8 bytes of u16 fields, then `size: usize` is aligned to
        // `usize`, then `real` follows one usize later.
        assert_eq!(offset_of!(Freq256, real), 2 * size_of::<usize>());
        assert_eq!(align_of::<Freq256>(), align_of::<usize>());
        assert_eq!(offset_of!(Fft, cols), 0);
        assert_eq!(offset_of!(Fft, rows), 2);
        assert_eq!(offset_of!(Fft, scratch_real), 2 * size_of::<usize>());
        assert_eq!(align_of::<Fft>(), align_of::<usize>());
        assert_eq!(offset_of!(Img16, cols), 0);
        assert_eq!(offset_of!(Img16, rows), 2);
        assert_eq!(offset_of!(Img16, byte_count), 2 * size_of::<usize>());
        assert_eq!(align_of::<Img16>(), align_of::<usize>());
        assert_eq!(offset_of!(Freq16, cols), 0);
        assert_eq!(offset_of!(Freq16, rows), 2);
        assert_eq!(offset_of!(Freq16, real), 2 * size_of::<usize>());
        assert_eq!(align_of::<Freq16>(), align_of::<usize>());
        assert_eq!(offset_of!(ImgBw, cols), 0);
        assert_eq!(offset_of!(ImgBw, rows), 2);
        assert_eq!(offset_of!(ImgBw, stride), 4);
        assert_eq!(size_of::<Hist256>(), 4 + 256 * 4);
    }

    #[test]
    fn constants_match_public_headers() {
        assert_eq!(IMPRO_MAX_CUSTOM_KERNEL_ROWS, 16);
        assert_eq!(IMPRO_MAX_CUSTOM_SHAPE_COLS, 16);
        assert_eq!(IMPRO_MAX_CUSTOM_NONLINEAR_ROWS, 9);
        assert_eq!(IMPRO_MAX_CUSTOM_NONLINEAR_COLS, 9);
    }
}
