import numpy as np
import pytest

from pdi.core.point_ops import (
    adjust_brightness_contrast,
    binarize,
    gamma_transform,
    log_transform,
)


def test_binarize_turns_only_values_above_the_threshold_white():
    image = np.array([[0, 127, 128, 255]], dtype=np.uint8)

    result = binarize(image, threshold=127)

    np.testing.assert_array_equal(result, [[0, 0, 255, 255]])
    np.testing.assert_array_equal(image, [[0, 127, 128, 255]])
    assert result.dtype == np.uint8


def test_binarize_uses_bgr_order_for_grayscale():
    image = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)

    result = binarize(image, threshold=50)

    np.testing.assert_array_equal(result, [[0, 255, 255]])


@pytest.mark.parametrize("shape", [(2, 3), (1, 2, 3)], ids=["cinza", "bgr"])
@pytest.mark.parametrize(
    ("operation", "parameters", "expected"),
    [
        pytest.param(
            adjust_brightness_contrast,
            {"brightness": -30, "contrast": 2.0},
            [0, 0, 0, 98, 226, 255],
            id="brilho-contraste-com-saturacao",
        ),
        pytest.param(gamma_transform, {"gamma": 2.0}, [0, 0, 1, 16, 64, 255], id="gama-escurece"),
        pytest.param(
            gamma_transform, {"gamma": 0.5}, [0, 16, 62, 128, 181, 255], id="gama-clareia"
        ),
        pytest.param(gamma_transform, {"gamma": 1.0}, [0, 1, 15, 64, 128, 255], id="gama-neutro"),
        pytest.param(log_transform, {}, [0, 32, 128, 192, 223, 255], id="log"),
    ],
)
def test_point_transforms_map_each_intensity_without_mutating_input(
    operation, parameters, expected, shape
):
    image = np.array([0, 1, 15, 64, 128, 255], dtype=np.uint8).reshape(shape)
    original = image.copy()

    result = operation(image, **parameters)

    np.testing.assert_array_equal(result, np.array(expected).reshape(shape))
    np.testing.assert_array_equal(image, original)
    assert result.dtype == np.uint8
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize("threshold", [-1, 256])
def test_binarize_rejects_threshold_outside_uint8(threshold):
    with pytest.raises(ValueError, match="limiar"):
        binarize(np.zeros((2, 2), dtype=np.uint8), threshold=threshold)


@pytest.mark.parametrize("brightness", [-256, 256])
def test_brightness_rejects_offset_outside_range(brightness):
    image = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError, match="brilho"):
        adjust_brightness_contrast(image, brightness=brightness, contrast=1.0)


@pytest.mark.parametrize("contrast", [-0.1, np.nan, np.inf])
def test_contrast_requires_a_finite_nonnegative_factor(contrast):
    image = np.zeros((2, 2), dtype=np.uint8)
    with pytest.raises(ValueError, match="contraste"):
        adjust_brightness_contrast(image, brightness=0, contrast=contrast)


@pytest.mark.parametrize("gamma", [0.0, -1.0, np.nan, np.inf])
def test_gamma_requires_a_finite_positive_exponent(gamma):
    with pytest.raises(ValueError, match="gama"):
        gamma_transform(np.zeros((2, 2), dtype=np.uint8), gamma=gamma)


@pytest.mark.parametrize(
    ("image", "error"),
    [
        (np.zeros((2, 2), dtype=np.float32), TypeError),
        (np.zeros((2, 2, 4), dtype=np.uint8), ValueError),
        (np.empty((0, 2), dtype=np.uint8), ValueError),
    ],
)
def test_rejects_images_outside_the_core_contract(image, error):
    with pytest.raises(error):
        log_transform(image)
