//! Error and result types for the safe ImPro Rust API.

use std::fmt;

use crate::ImageDimensions;

/// Result type used by the safe ImPro API.
pub type Result<T> = std::result::Result<T, Error>;

/// Errors reported by the safe Rust wrapper layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// At least one dimension is zero.
    InvalidDimensions(ImageDimensions),
    /// The C allocator failed to create the requested object.
    AllocationFailed(&'static str),
    /// Two images must have identical dimensions for the requested operation.
    IncompatibleDimensions {
        /// Required dimensions.
        expected: ImageDimensions,
        /// Actual dimensions.
        actual: ImageDimensions,
    },
    /// A replacement buffer does not match the image storage size.
    InvalidElementCount {
        /// Required element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },
    /// A row/column index is outside image bounds.
    IndexOutOfBounds {
        /// Row index.
        row: u16,
        /// Column index.
        col: u16,
        /// Image dimensions.
        dimensions: ImageDimensions,
    },
    /// The underlying C API requires different source and destination images.
    AliasingNotSupported(&'static str),
    /// A histogram or grayscale kernel definition is invalid.
    InvalidKernel(&'static str),
    /// A binary morphology shape definition is invalid.
    InvalidShape(&'static str),
    /// A `[lo, hi]` intensity range is not well-formed for the requested transform.
    InvalidRange {
        /// Lower bound.
        lo: u8,
        /// Upper bound.
        hi: u8,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions(dimensions) => {
                write!(
                    formatter,
                    "invalid image dimensions {}x{}",
                    dimensions.cols, dimensions.rows
                )
            }
            Self::AllocationFailed(kind) => write!(formatter, "failed to allocate {kind}"),
            Self::IncompatibleDimensions { expected, actual } => write!(
                formatter,
                "expected dimensions {}x{}, got {}x{}",
                expected.cols, expected.rows, actual.cols, actual.rows
            ),
            Self::InvalidElementCount { expected, actual } => {
                write!(formatter, "expected {expected} elements, got {actual}")
            }
            Self::IndexOutOfBounds {
                row,
                col,
                dimensions,
            } => write!(
                formatter,
                "index ({row}, {col}) is outside {}x{}",
                dimensions.cols, dimensions.rows
            ),
            Self::AliasingNotSupported(operation) => {
                write!(
                    formatter,
                    "{operation} requires distinct source and destination images"
                )
            }
            Self::InvalidKernel(reason) => write!(formatter, "invalid kernel: {reason}"),
            Self::InvalidShape(reason) => write!(formatter, "invalid shape: {reason}"),
            Self::InvalidRange { lo, hi } => {
                write!(formatter, "invalid intensity range [{lo}, {hi}]")
            }
        }
    }
}

impl std::error::Error for Error {}
