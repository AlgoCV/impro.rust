//! Safe wrapper for the Zig `Kernel256` grayscale filter family.

use impro_ffi as ffi;
use std::ptr::NonNull;

use crate::{Error, Result};

/// Nonlinear reducer applied by a custom-dimension nonlinear kernel.
///
/// `Median` requires the `rows * cols` window to be odd; even windows are
/// rejected with `Error::InvalidKernel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NonlinearOp {
    /// Per-window maximum reducer.
    Max,
    /// Per-window minimum reducer.
    Min,
    /// Per-window arithmetic-average reducer.
    Avg,
    /// Per-window harmonic-average reducer.
    HarmAvg,
    /// Per-window geometric-average reducer.
    GeomAvg,
    /// Per-window bitwise-AND reducer.
    And,
    /// Per-window bitwise-OR reducer.
    Or,
    /// Per-window bitwise-XOR reducer.
    Xor,
    /// Per-window median reducer (odd-sized window only).
    Median,
}

impl NonlinearOp {
    /// All nonlinear reducers selectable through `Kernel256::nonlinear`.
    pub const ALL: [Self; 9] = [
        Self::Max,
        Self::Min,
        Self::Avg,
        Self::HarmAvg,
        Self::GeomAvg,
        Self::And,
        Self::Or,
        Self::Xor,
        Self::Median,
    ];

    fn to_ffi(self) -> ffi::ImproNonlinearOp {
        match self {
            Self::Max => ffi::ImproNonlinearOp::Max,
            Self::Min => ffi::ImproNonlinearOp::Min,
            Self::Avg => ffi::ImproNonlinearOp::Avg,
            Self::HarmAvg => ffi::ImproNonlinearOp::HarmAvg,
            Self::GeomAvg => ffi::ImproNonlinearOp::GeomAvg,
            Self::And => ffi::ImproNonlinearOp::And,
            Self::Or => ffi::ImproNonlinearOp::Or,
            Self::Xor => ffi::ImproNonlinearOp::Xor,
            Self::Median => ffi::ImproNonlinearOp::Median,
        }
    }
}

/// Owned grayscale filter kernel backed by the opaque C API type.
#[derive(Debug)]
pub struct Kernel256 {
    pub(crate) pointer: NonNull<ffi::impro_kernel>,
}

impl Kernel256 {
    /// Maximum row count supported for custom `Kernel256` objects in the C bridge.
    pub const MAX_CUSTOM_ROWS: u8 = ffi::IMPRO_MAX_CUSTOM_KERNEL_ROWS as u8;
    /// Maximum column count supported for custom `Kernel256` objects in the C bridge.
    pub const MAX_CUSTOM_COLS: u8 = ffi::IMPRO_MAX_CUSTOM_KERNEL_COLS as u8;
    /// Maximum row count supported for custom nonlinear `Kernel256` objects.
    pub const MAX_CUSTOM_NONLINEAR_ROWS: u8 = ffi::IMPRO_MAX_CUSTOM_NONLINEAR_ROWS as u8;
    /// Maximum column count supported for custom nonlinear `Kernel256` objects.
    pub const MAX_CUSTOM_NONLINEAR_COLS: u8 = ffi::IMPRO_MAX_CUSTOM_NONLINEAR_COLS as u8;

    /// Allocates a custom signed zero-sum `Kernel256`.
    pub fn zero_sum(rows: u8, cols: u8, weights: &[i8]) -> Result<Self> {
        Self::validate_custom_dimensions(rows, cols, weights.len())?;
        Self::validate_zero_sum_weights(weights)?;

        let pointer =
            NonNull::new(unsafe { ffi::impro_kernel_zero_alloc(rows, cols, weights.as_ptr()) })
                .ok_or(Error::AllocationFailed("Kernel256"))?;
        Ok(Self { pointer })
    }

    /// Allocates a custom unsigned unit-sum `Kernel256`.
    pub fn unit_sum(rows: u8, cols: u8, weights: &[u8], denominator: u32) -> Result<Self> {
        Self::validate_custom_dimensions(rows, cols, weights.len())?;
        Self::validate_unit_weights(weights, denominator)?;

        let pointer = NonNull::new(unsafe {
            ffi::impro_kernel_unit_alloc(rows, cols, weights.as_ptr(), denominator)
        })
        .ok_or(Error::AllocationFailed("Kernel256"))?;
        Ok(Self { pointer })
    }

    /// Allocates a custom-dimension nonlinear box kernel that applies `op` to
    /// every `rows x cols` neighborhood. `NonlinearOp::Median` is restricted to
    /// odd-sized windows.
    pub fn nonlinear(rows: u8, cols: u8, op: NonlinearOp) -> Result<Self> {
        Self::validate_nonlinear_dimensions(rows, cols, op)?;
        let pointer = NonNull::new(unsafe {
            ffi::impro_kernel_nonlinear_alloc(rows, cols, op.to_ffi())
        })
        .ok_or(Error::AllocationFailed("Kernel256"))?;
        Ok(Self { pointer })
    }

    /// Allocates a custom-shape nonlinear kernel from a row-major 0/1 `shape`
    /// mask of length `rows * cols`. Only `Max`/`Min`/`And`/`Or`/`Xor` ops are
    /// supported; `Avg`/`HarmAvg`/`GeomAvg`/`Median` are rejected with
    /// `Error::InvalidKernel` because their reducers are not invariant under
    /// per-tap identity masking.
    pub fn nonlinear_shape(rows: u8, cols: u8, shape: &[u8], op: NonlinearOp) -> Result<Self> {
        Self::validate_nonlinear_shape(rows, cols, shape, op)?;
        let pointer = NonNull::new(unsafe {
            ffi::impro_kernel_nonlinear_custom_alloc(rows, cols, shape.as_ptr(), op.to_ffi())
        })
        .ok_or(Error::AllocationFailed("Kernel256"))?;
        Ok(Self { pointer })
    }

    fn validate_custom_dimensions(rows: u8, cols: u8, count: usize) -> Result<()> {
        if rows == 0 || rows > Self::MAX_CUSTOM_ROWS {
            return Err(Error::InvalidKernel("rows must be in 1..=16"));
        }
        if cols == 0 || cols > Self::MAX_CUSTOM_COLS {
            return Err(Error::InvalidKernel("cols must be in 1..=16"));
        }
        let expected = usize::from(rows) * usize::from(cols);
        if count != expected {
            return Err(Error::InvalidElementCount {
                expected,
                actual: count,
            });
        }
        Ok(())
    }

    fn validate_nonlinear_dimensions(rows: u8, cols: u8, op: NonlinearOp) -> Result<()> {
        if rows == 0 || rows > Self::MAX_CUSTOM_NONLINEAR_ROWS {
            return Err(Error::InvalidKernel("rows must be in 1..=9"));
        }
        if cols == 0 || cols > Self::MAX_CUSTOM_NONLINEAR_COLS {
            return Err(Error::InvalidKernel("cols must be in 1..=9"));
        }
        if matches!(op, NonlinearOp::Median)
            && (u32::from(rows) * u32::from(cols)) & 1 == 0
        {
            return Err(Error::InvalidKernel(
                "median nonlinear kernel requires an odd-sized window",
            ));
        }
        Ok(())
    }

    fn validate_nonlinear_shape(
        rows: u8,
        cols: u8,
        shape: &[u8],
        op: NonlinearOp,
    ) -> Result<()> {
        if rows == 0 || rows > Self::MAX_CUSTOM_NONLINEAR_ROWS {
            return Err(Error::InvalidKernel("rows must be in 1..=9"));
        }
        if cols == 0 || cols > Self::MAX_CUSTOM_NONLINEAR_COLS {
            return Err(Error::InvalidKernel("cols must be in 1..=9"));
        }
        let expected = usize::from(rows) * usize::from(cols);
        if shape.len() != expected {
            return Err(Error::InvalidElementCount {
                expected,
                actual: shape.len(),
            });
        }
        match op {
            NonlinearOp::Max
            | NonlinearOp::Min
            | NonlinearOp::And
            | NonlinearOp::Or
            | NonlinearOp::Xor => {}
            NonlinearOp::Avg | NonlinearOp::HarmAvg | NonlinearOp::GeomAvg | NonlinearOp::Median => {
                return Err(Error::InvalidKernel(
                    "custom-shape nonlinear kernel supports only Max/Min/And/Or/Xor",
                ));
            }
        }
        let mut any_active = false;
        for &weight in shape {
            if weight > 1 {
                return Err(Error::InvalidKernel(
                    "custom-shape nonlinear weights must be 0 or 1",
                ));
            }
            if weight == 1 {
                any_active = true;
            }
        }
        if !any_active {
            return Err(Error::InvalidKernel(
                "custom-shape nonlinear kernel requires at least one active tap",
            ));
        }
        Ok(())
    }

    fn validate_zero_sum_weights(weights: &[i8]) -> Result<()> {
        let sum = weights
            .iter()
            .fold(0i32, |sum, weight| sum + i32::from(*weight));
        if sum == 0 {
            Ok(())
        } else {
            Err(Error::InvalidKernel("zero-sum weights must sum to zero"))
        }
    }

    fn validate_unit_weights(weights: &[u8], denominator: u32) -> Result<()> {
        if denominator == 0 {
            return Err(Error::InvalidKernel(
                "denominator must be greater than zero",
            ));
        }
        let sum = weights
            .iter()
            .fold(0u64, |sum, weight| sum + u64::from(*weight));
        if sum == u64::from(denominator) {
            Ok(())
        } else {
            Err(Error::InvalidKernel("unit weights must sum to denominator"))
        }
    }
}

impl Drop for Kernel256 {
    fn drop(&mut self) {
        unsafe { ffi::impro_kernel_free(self.pointer.as_ptr()) }
    }
}

// Kernel objects are immutable after construction and owned by this wrapper.
unsafe impl Send for Kernel256 {}
// Kernel objects are immutable after construction and used through const C pointers.
unsafe impl Sync for Kernel256 {}
