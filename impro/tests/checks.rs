#![allow(missing_docs)]

use impro::{
    BinaryOperation, Ca256, Error, Fft, Freq256, GrayOperation, HistogramOperation,
    ImageDimensions, Img256, ImgBw, Kernel256, NonlinearOp, Result, SegConn, ShapeBw,
    Img16,
};

fn expect_error<T>(expected: Error, result: Result<T>) {
    match result {
        Ok(_) => panic!("expected {expected:?}, got success"),
        Err(actual) => assert_eq!(actual, expected),
    }
}

#[test]
fn grayscale_allocation_copies_and_applies_operations() -> Result<()> {
    let zeroed = Img256::new(2, 1)?;
    assert_eq!(zeroed.read_pixels(), [0, 0]);

    let mut lhs = Img256::from_pixels(4, 1, &[250, 10, 0xCC, 0xAA])?;
    let rhs = Img256::from_pixels(4, 1, &[10, 20, 0xAA, 0x0F])?;

    lhs.apply(GrayOperation::AddSaturate, &rhs)?;
    assert_eq!(&lhs.pixels()[0..2], [255, 30]);

    lhs.apply(GrayOperation::And, &rhs)?;
    assert_eq!(lhs.pixels()[0], 10);

    lhs.invert();
    assert_eq!(lhs.pixels()[0], 245);
    Ok(())
}

#[test]
fn every_grayscale_operation_dispatches() -> Result<()> {
    let cases = [
        (GrayOperation::AddSaturate, [255, 30, 150, 0]),
        (GrayOperation::AddWrap, [4, 30, 150, 0]),
        (GrayOperation::DiffSaturate, [240, 0, 50, 0]),
        (GrayOperation::DiffWrap, [240, 246, 50, 0]),
        (GrayOperation::Average, [130, 15, 75, 0]),
        (GrayOperation::Minimum, [10, 10, 50, 0]),
        (GrayOperation::Maximum, [250, 20, 100, 0]),
        (GrayOperation::HarmonicAverage, [19, 13, 66, 0]),
        (GrayOperation::GeometricAverage, [50, 14, 70, 0]),
        (GrayOperation::And, [10, 0, 32, 0]),
        (GrayOperation::Or, [250, 30, 118, 0]),
        (GrayOperation::Xor, [240, 30, 86, 0]),
    ];
    assert_eq!(GrayOperation::ALL.len(), cases.len());

    for (operation, expected) in cases {
        let mut lhs = Img256::from_pixels(4, 1, &[250, 10, 100, 0])?;
        let rhs = Img256::from_pixels(4, 1, &[10, 20, 50, 0])?;
        lhs.apply(operation, &rhs)?;
        assert_eq!(lhs.pixels(), expected);
    }
    Ok(())
}

#[test]
fn grayscale_thresholds_into_packed_binary_image() -> Result<()> {
    let gray = Img256::from_pixels(8, 1, &[0, 127, 128, 129, 255, 1, 2, 3])?;
    let binary = gray.thresholded(128)?;

    assert_eq!(binary.read_words(), [0b0001_1100]);
    assert!(binary.bit(0, 2)?);
    assert!(!binary.bit(0, 1)?);
    Ok(())
}

#[test]
fn frequency_transform_roundtrips_grayscale_image() -> Result<()> {
    let source = Img256::from_pixels(
        4,
        4,
        &[
            0, 17, 34, 51,
            68, 85, 102, 119,
            136, 153, 170, 187,
            204, 221, 238, 255,
        ],
    )?;

    let frequency = source.fft()?;
    assert_eq!(frequency.dimensions(), source.dimensions());
    assert_eq!(frequency.len(), source.len());
    assert_eq!(frequency.real()[0], 2_040);
    assert!(frequency.imag().iter().all(|coefficient| coefficient.abs() <= 61_440));

    let reconstructed = Img256::from_inverse_fft(&frequency)?;
    assert_eq!(reconstructed.pixels(), source.pixels());

    let mut incompatible = Freq256::new(2, 2)?;
    let mut incompatible_work = Fft::new(2, 2)?;
    expect_error(
        Error::IncompatibleDimensions {
            expected: incompatible.dimensions(),
            actual: source.dimensions(),
        },
        incompatible_work.forward(&mut incompatible, &source),
    );
    Ok(())
}

#[test]
fn packed_binary_expands_into_grayscale_image() -> Result<()> {
    let mut binary = ImgBw::new(40, 2)?;
    binary.replace_words(&[0xFFFF_FFFF, 0b0000_0001, 0, 0])?;

    let gray = binary.to_gray()?;
    let expected: Vec<u8> = (0..80)
        .map(|i| match i {
            0..=31 => 255,
            32 => 255,
            _ => 0,
        })
        .collect();
    assert_eq!(gray.pixels(), expected.as_slice());
    Ok(())
}

#[test]
fn histograms_and_ca_kernels_work() -> Result<()> {
    let gray = Img256::from_pixels(4, 2, &[0, 3, 3, 7, 7, 7, 9, 255])?;
    let mut hist = gray.histogram()?;

    assert_eq!(hist.size(), 8);
    assert_eq!(hist.count(0), 1);
    assert_eq!(hist.count(3), 2);
    assert_eq!(hist.count(7), 3);
    assert_eq!(hist.count(255), 1);
    assert_eq!(hist.counts()[7], 3);

    let mask = Img256::from_pixels(4, 2, &[3, 7, 7, 7, 7, 7, 7, 7])?;
    let mask_hist = mask.histogram()?;
    hist.apply(HistogramOperation::DiffSaturate, &mask_hist);
    assert_eq!(hist.size(), 8);
    assert_eq!(hist.count(3), 1);
    assert_eq!(hist.count(7), 0);

    let smooth_src = Img256::from_pixels(
        4,
        4,
        &[9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11],
    )?;
    let smooth_hist = smooth_src.histogram()?;
    let ca = Ca256::new(&[1, 2, 1], 4)?;
    let smoothed = smooth_hist.convolved(&ca)?;

    assert_eq!(smoothed.size(), 16);
    assert_eq!(smoothed.count(8), 1);
    assert_eq!(smoothed.count(9), 4);
    assert_eq!(smoothed.count(10), 6);
    assert_eq!(smoothed.count(11), 4);
    assert_eq!(smoothed.count(12), 1);
    Ok(())
}

#[test]
fn every_histogram_operation_dispatches() -> Result<()> {
    let cases = [
        (
            HistogramOperation::AddSaturate,
            [(1, 4), (2, 5), (3, 1), (4, 2)],
        ),
        (
            HistogramOperation::DiffSaturate,
            [(1, 2), (2, 0), (3, 1), (4, 0)],
        ),
        (HistogramOperation::And, [(1, 1), (2, 2), (3, 0), (4, 0)]),
        (HistogramOperation::Or, [(1, 3), (2, 3), (3, 1), (4, 2)]),
        (HistogramOperation::Xor, [(1, 2), (2, 1), (3, 1), (4, 2)]),
    ];
    assert_eq!(HistogramOperation::ALL.len(), cases.len());

    for (operation, expected_counts) in cases {
        let mut dst = Img256::from_pixels(6, 1, &[1, 1, 1, 2, 2, 3])?.histogram()?;
        let src = Img256::from_pixels(6, 1, &[1, 2, 2, 2, 4, 4])?.histogram()?;
        dst.apply(operation, &src);
        assert_eq!(dst.size(), 6);
        for (bin, count) in expected_counts {
            assert_eq!(dst.count(bin), count);
        }
    }

    let mut hist = Img256::from_pixels(4, 1, &[1, 1, 1, 2])?.histogram()?;
    hist.invert();
    assert_eq!(hist.size(), 4);
    assert_eq!(hist.count(1), !3u32);
    hist.clear();
    assert_eq!(hist.size(), 0);
    Ok(())
}

#[test]
fn binary_operations_preserve_padding_contract() -> Result<()> {
    let mut lhs = ImgBw::new(33, 1)?;
    let mut rhs = ImgBw::new(33, 1)?;
    lhs.replace_words(&[0xAAAA_AAAA, 0xFFFF_FFFF])?;
    rhs.replace_words(&[0x5555_5555, 0xFFFF_FFFF])?;

    lhs.apply(BinaryOperation::Xor, &rhs)?;
    assert_eq!(lhs.read_words(), [0xFFFF_FFFF, 0]);

    lhs.invert();
    assert_eq!(lhs.read_words(), [0, 1]);
    Ok(())
}

#[test]
fn every_binary_operation_dispatches() -> Result<()> {
    let cases = [
        (BinaryOperation::And, [0, 1]),
        (BinaryOperation::Or, [0xFFFF_FFFF, 1]),
        (BinaryOperation::Xor, [0xFFFF_FFFF, 0]),
    ];
    assert_eq!(BinaryOperation::ALL.len(), cases.len());

    for (operation, expected) in cases {
        let mut lhs = ImgBw::new(33, 1)?;
        let mut rhs = ImgBw::new(33, 1)?;
        lhs.replace_words(&[0xAAAA_AAAA, 0xFFFF_FFFF])?;
        rhs.replace_words(&[0x5555_5555, 0xFFFF_FFFF])?;
        lhs.apply(operation, &rhs)?;
        assert_eq!(lhs.words(), expected);
    }
    Ok(())
}

#[test]
fn morphology_uses_box_shape() -> Result<()> {
    let mut src = ImgBw::new(5, 5)?;
    src.set_bit(2, 2, true)?;

    let shape = ShapeBw::custom(3, 3, &[0b111, 0b111, 0b111])?;
    let dst = src.dilated(&shape)?;

    assert_eq!(dst.read_words(), [0, 0b1110, 0b1110, 0b1110, 0]);
    Ok(())
}

#[test]
fn morphology_uses_custom_shape_bw() -> Result<()> {
    let mut src = ImgBw::new(5, 5)?;
    src.set_bit(2, 2, true)?;

    let shape = ShapeBw::custom(3, 3, &[0b010, 0b111, 0b010])?;
    let dst = src.dilated(&shape)?;

    assert_eq!(dst.read_words(), [0, 0b00100, 0b01110, 0b00100, 0]);
    Ok(())
}

#[test]
fn binary_segmentation_labels_components() -> Result<()> {
    let mut src = ImgBw::new(3, 3)?;
    src.set_bit(0, 0, true)?;
    src.set_bit(1, 1, true)?;
    src.set_bit(2, 2, true)?;

    let cross = src.segmented(SegConn::Cross)?;
    let square = src.segmented(SegConn::Square)?;

    assert_eq!(SegConn::ALL.len(), 2);
    assert_eq!(cross.pixels(), [1, 0, 0, 0, 2, 0, 0, 0, 3]);
    assert_eq!(square.pixels(), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
    Ok(())
}

#[test]
fn kernels_filter256_images() -> Result<()> {
    let src = Img256::from_pixels(5, 5, &[16; 25])?;
    let kernel = Kernel256::unit_sum(3, 3, &[1, 2, 1, 2, 4, 2, 1, 2, 1], 16)?;
    let dst = src.filtered(&kernel)?;

    assert_eq!(dst.pixels()[2 * 5 + 2], 16);
    Ok(())
}

#[test]
fn custom_kernel256_filters_images() -> Result<()> {
    let src = Img256::from_pixels(
        5,
        5,
        &[
            0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 4, 5, 6, 0, 0, 7, 8, 9, 0, 0, 0, 0, 0, 0,
        ],
    )?;
    let kernel = Kernel256::unit_sum(3, 3, &[1; 9], 9)?;
    let dst = src.filtered(&kernel)?;

    assert_eq!(dst.pixels()[2 * 5 + 2], 5);
    Ok(())
}

#[test]
fn custom_nonlinear_kernel_dispatches_each_reducer() -> Result<()> {
    let src = Img256::from_pixels(
        5,
        5,
        &[
            0, 0, 0, 0, 0, 0, 1, 2, 3, 0, 0, 4, 5, 6, 0, 0, 7, 8, 9, 0, 0, 0, 0, 0, 0,
        ],
    )?;
    let expected = [
        (NonlinearOp::Median, 5),
        (NonlinearOp::Max, 9),
        (NonlinearOp::Min, 1),
        (NonlinearOp::Avg, 5),
        (NonlinearOp::HarmAvg, 3),
        (NonlinearOp::GeomAvg, 4),
        (NonlinearOp::And, 0),
        (NonlinearOp::Or, 15),
        (NonlinearOp::Xor, 1),
    ];
    assert_eq!(NonlinearOp::ALL.len(), expected.len());

    for (op, center) in expected {
        let kernel = Kernel256::nonlinear(3, 3, op)?;
        let dst = src.filtered(&kernel)?;
        assert_eq!(dst.pixels()[2 * 5 + 2], center, "op = {op:?}");
    }
    Ok(())
}

#[test]
fn custom_nonlinear_kernel_supports_larger_windows() -> Result<()> {
    let mut pixels = [0u8; 9 * 9];
    pixels[4 * 9 + 4] = 9;
    let src = Img256::from_pixels(9, 9, &pixels)?;

    let max_kernel = Kernel256::nonlinear(5, 5, NonlinearOp::Max)?;
    let max_dst = src.filtered(&max_kernel)?;
    assert_eq!(max_dst.pixels()[4 * 9 + 4], 9);

    let median_kernel = Kernel256::nonlinear(5, 5, NonlinearOp::Median)?;
    let median_dst = src.filtered(&median_kernel)?;
    assert_eq!(median_dst.pixels()[4 * 9 + 4], 0);
    Ok(())
}

#[test]
fn custom_nonlinear_kernel_rejects_invalid_inputs() {
    expect_error(
        Error::InvalidKernel("rows must be in 1..=9"),
        Kernel256::nonlinear(0, 3, NonlinearOp::Max),
    );
    expect_error(
        Error::InvalidKernel("rows must be in 1..=9"),
        Kernel256::nonlinear(10, 3, NonlinearOp::Max),
    );
    expect_error(
        Error::InvalidKernel("cols must be in 1..=9"),
        Kernel256::nonlinear(3, 0, NonlinearOp::Max),
    );
    expect_error(
        Error::InvalidKernel("cols must be in 1..=9"),
        Kernel256::nonlinear(3, 10, NonlinearOp::Max),
    );
    expect_error(
        Error::InvalidKernel("median nonlinear kernel requires an odd-sized window"),
        Kernel256::nonlinear(2, 3, NonlinearOp::Median),
    );
}

#[test]
fn custom_shape_nonlinear_kernel_dispatches_supported_reducers() -> Result<()> {
    // Cross shape selects the four neighbors + center of a 3x3 patch.
    // For pixels { 1..=9 } row-major, the active taps at (1,1) are
    // { 2, 4, 5, 6, 8 } — see test/integration/c_api.zig for the same case.
    let shape: [u8; 9] = [0, 1, 0, 1, 1, 1, 0, 1, 0];
    let pixels: Vec<u8> = (1u8..=9).collect();
    let src = Img256::from_pixels(3, 3, &pixels)?;
    let expected: &[(NonlinearOp, u8)] = &[
        (NonlinearOp::Max, 8),
        (NonlinearOp::Min, 2),
        (NonlinearOp::And, 0),
        (NonlinearOp::Or, 15),
        (NonlinearOp::Xor, 13),
    ];
    for (op, expected_value) in expected {
        let kernel = Kernel256::nonlinear_shape(3, 3, &shape, *op)?;
        let dst = src.filtered(&kernel)?;
        assert_eq!(dst.pixels()[1 * 3 + 1], *expected_value, "op {op:?}");
    }
    Ok(())
}

#[test]
fn custom_shape_nonlinear_kernel_rejects_invalid_inputs() {
    let cross: [u8; 9] = [0, 1, 0, 1, 1, 1, 0, 1, 0];
    expect_error(
        Error::InvalidKernel("rows must be in 1..=9"),
        Kernel256::nonlinear_shape(0, 3, &cross, NonlinearOp::Max),
    );
    expect_error(
        Error::InvalidKernel("rows must be in 1..=9"),
        Kernel256::nonlinear_shape(10, 3, &cross, NonlinearOp::Max),
    );
    expect_error(
        Error::InvalidKernel("cols must be in 1..=9"),
        Kernel256::nonlinear_shape(3, 0, &cross, NonlinearOp::Max),
    );
    expect_error(
        Error::InvalidKernel("cols must be in 1..=9"),
        Kernel256::nonlinear_shape(3, 10, &cross, NonlinearOp::Max),
    );
    expect_error(
        Error::InvalidElementCount {
            expected: 9,
            actual: 8,
        },
        Kernel256::nonlinear_shape(3, 3, &cross[..8], NonlinearOp::Max),
    );
    let unsupported = [
        NonlinearOp::Avg,
        NonlinearOp::HarmAvg,
        NonlinearOp::GeomAvg,
        NonlinearOp::Median,
    ];
    for op in unsupported {
        expect_error(
            Error::InvalidKernel(
                "custom-shape nonlinear kernel supports only Max/Min/And/Or/Xor",
            ),
            Kernel256::nonlinear_shape(3, 3, &cross, op),
        );
    }
    let bad: [u8; 9] = [0, 1, 0, 1, 2, 1, 0, 1, 0];
    expect_error(
        Error::InvalidKernel("custom-shape nonlinear weights must be 0 or 1"),
        Kernel256::nonlinear_shape(3, 3, &bad, NonlinearOp::Max),
    );
    let zero: [u8; 9] = [0; 9];
    expect_error(
        Error::InvalidKernel("custom-shape nonlinear kernel requires at least one active tap"),
        Kernel256::nonlinear_shape(3, 3, &zero, NonlinearOp::Max),
    );
}

#[test]
fn resample_and_crop_operate_on_img256() -> Result<()> {
    use impro::Resampling;
    let src = Img256::from_pixels(
        2,
        2,
        &[10, 20, 30, 40],
    )?;
    let dst = src.resample(4, 4, Resampling::Nearest)?;
    assert_eq!(dst.dimensions().cols, 4);
    assert_eq!(dst.dimensions().rows, 4);
    assert_eq!(dst.pixels()[0], 10);
    assert_eq!(dst.pixels()[1], 10);
    assert_eq!(dst.pixels()[2], 20);

    let kernel = Kernel256::unit_sum(3, 3, &[1; 9], 9)?;
    let dst_k = src.resample_kernel(4, 4, &kernel)?;
    assert_eq!(dst_k.dimensions().cols, 4);

    let cropped = src.crop(4, 4, 1, 1, 255)?;
    assert_eq!(cropped.dimensions().cols, 4);
    assert_eq!(cropped.pixels()[0], 255);
    assert_eq!(cropped.pixels()[5], 10);
    Ok(())
}

#[test]
fn resample_and_crop_operate_on_img16() -> Result<()> {
    use impro::Resampling;
    let src_256 = Img256::from_pixels(
        2,
        2,
        &[0x10, 0x20, 0x30, 0x40],
    )?;
    let src = Img16::from_img256(&src_256)?;
    let dst = src.resample(4, 4, Resampling::Nearest)?;
    assert_eq!(dst.dimensions().cols, 4);
    assert_eq!(dst.dimensions().rows, 4);

    let kernel = Kernel256::unit_sum(3, 3, &[1; 9], 9)?;
    let dst_k = src.resample_kernel(4, 4, &kernel)?;
    assert_eq!(dst_k.dimensions().cols, 4);

    let cropped = src.crop(4, 4, 1, 1, 15)?;
    assert_eq!(cropped.dimensions().cols, 4);
    Ok(())
}

#[test]
fn binary_to_gray_expands_bits_to_bytes() -> Result<()> {
    let mut binary = ImgBw::new(3, 2)?;
    binary.set_bit(0, 1, true)?;
    binary.set_bit(1, 0, true)?;
    binary.set_bit(1, 1, true)?;

    let expected = [0, 255, 0, 255, 255, 0];
    let gray = binary.to_gray()?;
    assert_eq!(gray.dimensions(), binary.dimensions());
    assert_eq!(gray.pixels(), expected);
    Ok(())
}

#[test]
fn invalid_dimensions_throw_before_calling_c() {
    expect_error(
        Error::InvalidDimensions(ImageDimensions::new(0, 1)),
        Img256::new(0, 1),
    );

    expect_error(
        Error::InvalidDimensions(ImageDimensions::new(1, 0)),
        ImgBw::new(1, 0),
    );

    expect_error(
        Error::InvalidKernel("unit weights must sum to denominator"),
        Kernel256::unit_sum(3, 3, &[1; 9], 8),
    );

    expect_error(
        Error::InvalidKernel("zero-sum weights must sum to zero"),
        Kernel256::zero_sum(3, 3, &[1; 9]),
    );

    expect_error(
        Error::InvalidShape("rows must be in 1..=16"),
        ShapeBw::custom(0, 3, &[0, 0, 0]),
    );
}

#[test]
fn rust_validation_boundaries() -> Result<()> {
    let mut gray = Img256::from_pixels(2, 1, &[1, 2])?;
    expect_error(
        Error::InvalidElementCount {
            expected: 2,
            actual: 1,
        },
        gray.replace_pixels(&[1]),
    );

    let mut binary = ImgBw::new(33, 1)?;
    assert_eq!(binary.stride(), 2);
    assert_eq!(binary.word_count(), 2);
    expect_error(
        Error::InvalidElementCount {
            expected: 2,
            actual: 1,
        },
        binary.replace_words(&[0]),
    );
    expect_error(
        Error::IndexOutOfBounds {
            row: 0,
            col: 33,
            dimensions: binary.dimensions(),
        },
        binary.bit(0, 33),
    );
    expect_error(
        Error::IndexOutOfBounds {
            row: 1,
            col: 0,
            dimensions: binary.dimensions(),
        },
        binary.set_bit(1, 0, true),
    );

    let other_gray = Img256::from_pixels(1, 2, &[1, 2])?;
    expect_error(
        Error::IncompatibleDimensions {
            expected: gray.dimensions(),
            actual: other_gray.dimensions(),
        },
        gray.apply(GrayOperation::AddWrap, &other_gray),
    );
    expect_error(
        Error::IncompatibleDimensions {
            expected: gray.dimensions(),
            actual: other_gray.dimensions(),
        },
        gray.threshold(&mut ImgBw::new(1, 2)?, 1),
    );

    expect_error(
        Error::InvalidElementCount {
            expected: 9,
            actual: 8,
        },
        Kernel256::unit_sum(3, 3, &[1; 8], 8),
    );
    expect_error(
        Error::InvalidKernel("denominator must be greater than zero"),
        Kernel256::unit_sum(1, 1, &[1], 0),
    );
    expect_error(
        Error::InvalidElementCount {
            expected: 3,
            actual: 2,
        },
        ShapeBw::custom(3, 3, &[0, 0]),
    );
    Ok(())
}
