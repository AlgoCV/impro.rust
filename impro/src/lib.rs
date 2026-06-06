//! Safe Rust wrappers for the ImPro C API.
//!
//! The modules mirror the Zig implementation: `gv256` for 8-bit grayscale
//! processing and `binary` for packed one-bit images. Image-file decode/encode
//! support lives outside this crate (in the standalone CLI package).

pub mod binary;
mod error;
pub mod gv256;
pub mod gv16;
pub mod rgb;
mod types;

pub use binary::{BinaryOperation, Feature, Features, ImgBw, SegConn, ShapeBw, measure};
pub use error::{Error, Result};
pub use gv256::{
    Ca256, Fft, Freq256, GrayOperation, Hist256, HistogramOperation, Img256, Kernel256, NonlinearOp,
};
pub use gv16::{Freq16, Img16};
pub use rgb::{ImgRgb, Rgb};
pub use types::{ImageDimensions, Resampling};
