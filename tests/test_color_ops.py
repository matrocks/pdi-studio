import cv2
import numpy as np
import pytest

from pdi.core.color_ops import (
    compute_histogram,
    convert_color,
    equalize_histogram,
    split_channels,
)


@pytest.fixture
def primary_colors_bgr():
    return np.array([[[0, 0, 255], [0, 255, 0], [255, 0, 0]]], dtype=np.uint8)


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("GRAY", [[76, 150, 29]]),
        ("RGB", [[[255, 0, 0], [0, 255, 0], [0, 0, 255]]]),
        ("HSV", [[[0, 255, 255], [60, 255, 255], [120, 255, 255]]]),
    ],
)
def test_convert_color_from_bgr(primary_colors_bgr, target, expected):
    original = primary_colors_bgr.copy()

    result = convert_color(primary_colors_bgr, target=target)

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(primary_colors_bgr, original)
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("GRAY", [[8, 155]]),
        ("RGB", [[[8, 8, 8], [155, 155, 155]]]),
        ("HSV", [[[0, 0, 8], [0, 0, 155]]]),
    ],
)
def test_convert_color_from_grayscale(target, expected):
    image = np.array([[8, 155]], dtype=np.uint8)

    result = convert_color(image, target=target)

    np.testing.assert_array_equal(result, expected)
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize(
    ("space", "expected"),
    [
        ("RGB", [[[255, 0, 0]], [[0, 255, 0]], [[0, 0, 255]]]),
        ("HSV", [[[0, 60, 120]], [[255, 255, 255]], [[255, 255, 255]]]),
    ],
)
def test_split_channels_returns_planes_in_order(primary_colors_bgr, space, expected):
    channels = split_channels(primary_colors_bgr, space=space)

    for channel, plane in zip(channels, expected, strict=True):
        np.testing.assert_array_equal(channel, plane)
        assert channel.dtype == np.uint8


def test_color_operations_reject_unsupported_spaces(primary_colors_bgr):
    with pytest.raises(ValueError, match="destino"):
        convert_color(primary_colors_bgr, target="BGR")

    with pytest.raises(ValueError, match="decomposição"):
        split_channels(primary_colors_bgr, space="GRAY")


def test_histogram_counts_grayscale_intensities():
    image = np.array([[0, 1, 1, 255]], dtype=np.uint8)
    expected = np.zeros(256, dtype=np.int64)
    expected[[0, 1, 255]] = [1, 2, 1]

    histogram = compute_histogram(image)

    assert list(histogram) == ["GRAY"]
    np.testing.assert_array_equal(histogram["GRAY"], expected)
    assert histogram["GRAY"].dtype == np.int64


def test_histogram_counts_bgr_channels_separately():
    image = np.array([[[0, 1, 2], [0, 128, 255]]], dtype=np.uint8)

    histogram = compute_histogram(image)

    assert list(histogram) == ["R", "G", "B"]
    for name, values in {"R": [2, 255], "G": [1, 128], "B": [0, 0]}.items():
        expected = np.bincount(values, minlength=256)
        np.testing.assert_array_equal(histogram[name], expected)


def test_equalization_subtracts_the_first_occupied_cumulative_count():
    image = np.array([[50, 50, 100, 150]], dtype=np.uint8)

    result = equalize_histogram(image)

    np.testing.assert_array_equal(result, [[0, 0, 128, 255]])
    np.testing.assert_array_equal(image, [[50, 50, 100, 150]])
    assert result.dtype == np.uint8


@pytest.mark.parametrize(
    "image",
    [
        np.full((2, 3), 90, dtype=np.uint8),
        np.array([[[200, 100, 50], [0, 100, 125]]], dtype=np.uint8),
    ],
    ids=["cinza-uniforme", "bgr-com-brilho-uniforme"],
)
def test_equalization_preserves_images_with_constant_brightness(image):
    result = equalize_histogram(image)

    np.testing.assert_array_equal(result, image)
    assert not np.shares_memory(result, image)


def test_equalization_adjusts_y_and_preserves_chroma_within_color_range():
    ycrcb = np.array([[[30, 128, 128], [100, 148, 118], [220, 128, 128]]], dtype=np.uint8)
    image = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    original = image.copy()

    result = equalize_histogram(image)
    result_ycrcb = cv2.cvtColor(result, cv2.COLOR_BGR2YCrCb)

    np.testing.assert_array_equal(result_ycrcb[:, :, 0], [[0, 128, 255]])
    np.testing.assert_allclose(result_ycrcb[:, :, 1:], ycrcb[:, :, 1:], atol=1, rtol=0)
    np.testing.assert_array_equal(image, original)
    assert result.dtype == np.uint8
