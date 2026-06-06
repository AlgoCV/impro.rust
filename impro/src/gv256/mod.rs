//! Grayscale 8-bit image processing wrappers.

mod ca256;
mod fft;
mod freq256;
mod hist256;
pub(crate) mod img256;
mod kernel256;

pub use ca256::Ca256;
pub use fft::Fft;
pub use freq256::Freq256;
pub use hist256::{Hist256, HistogramOperation};
pub use img256::{GrayOperation, Img256};
pub use kernel256::{Kernel256, NonlinearOp};
