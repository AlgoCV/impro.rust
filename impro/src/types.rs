//! Shared Rust value types used by ImPro wrappers.

/// Two-dimensional image extent accepted by ImPro.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageDimensions {
    /// Number of columns in the image.
    pub cols: u16,
    /// Number of rows in the image.
    pub rows: u16,
}

impl ImageDimensions {
    /// Creates image dimensions.
    #[must_use]
    pub const fn new(cols: u16, rows: u16) -> Self {
        Self { cols, rows }
    }

    pub(crate) const fn is_valid(self) -> bool {
        self.cols > 0 && self.rows > 0
    }

    pub(crate) fn element_count(self) -> usize {
        usize::from(self.cols) * usize::from(self.rows)
    }
}

/// Classic reconstruction strategy for resampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Resampling {
    /// Pick the source pixel nearest to the mapped position (1 tap/axis).
    Nearest = 0,
    /// Blend the surrounding 2 source pixels per axis by their phase (2 taps).
    Bilinear = 1,
    /// Catmull-Rom cubic over 4 source pixels per axis (4 taps); sharper.
    Bicubic = 2,
}
