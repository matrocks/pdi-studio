from math import hypot

import numpy as np
import pytest

from pdi.core.frequency_ops import frequency_high_pass, frequency_low_pass


@pytest.mark.parametrize("shape", [(1, 1), (5, 7), (4, 6, 3)], ids=["1px", "cinza", "bgr"])
def test_frequency_filters_on_a_constant_image(shape):
    image = np.full(shape, 90, dtype=np.uint8)

    low = frequency_low_pass(image, cutoff=0.18)
    high = frequency_high_pass(image, cutoff=0.18)

    np.testing.assert_array_equal(low, image)
    np.testing.assert_array_equal(high, np.zeros_like(image))


@pytest.mark.parametrize("cutoff", [0.0, 0.125])
def test_frequency_filters_separate_the_mean_from_a_period_four_pattern(cutoff):
    image = np.tile(np.array([180, 100, 20, 100], dtype=np.uint8), (5, 2))

    low = frequency_low_pass(image, cutoff=cutoff)
    high = frequency_high_pass(image, cutoff=cutoff)

    np.testing.assert_array_equal(low, np.full_like(image, 100))
    np.testing.assert_array_equal(high, np.tile([80, 0, 80, 0], (5, 2)))


@pytest.mark.parametrize("transpose", [False, True], ids=["horizontal", "vertical"])
def test_cutoff_separates_known_frequencies_along_either_axis(transpose):
    image = np.tile(np.array([160, 80, 80, 80], dtype=np.uint8), (5, 2))
    expected_low = np.tile([140, 100, 60, 100], (5, 2))
    if transpose:
        image = image.T
        expected_low = expected_low.T

    low = frequency_low_pass(image, cutoff=0.25)
    high = frequency_high_pass(image, cutoff=0.25)

    np.testing.assert_array_equal(low, expected_low)
    np.testing.assert_array_equal(high, np.full_like(image, 20))


def test_low_pass_includes_a_frequency_on_the_cutoff():
    image = np.zeros((1, 10), dtype=np.uint8)
    image[0, 0] = 200

    low = frequency_low_pass(image, cutoff=0.3)

    assert low[0, 0] == 140


def test_radial_cutoff_accounts_for_diagonal_frequencies():
    image = np.array([[120, 80], [80, 120]], dtype=np.uint8)

    low = frequency_low_pass(image, cutoff=0.5)
    high = frequency_high_pass(image, cutoff=0.5)

    np.testing.assert_array_equal(low, np.full_like(image, 100))
    np.testing.assert_array_equal(high, np.full_like(image, 20))


def test_largest_cutoff_preserves_the_image_with_odd_dimensions():
    image = np.arange(35, dtype=np.uint8).reshape(5, 7) * 7
    cutoff = hypot(0.5, 0.5)

    low = frequency_low_pass(image, cutoff=cutoff)
    high = frequency_high_pass(image, cutoff=cutoff)

    np.testing.assert_array_equal(low, image)
    np.testing.assert_array_equal(high, np.zeros_like(image))


def test_low_pass_clips_negative_values_after_reconstruction():
    image = np.array([[255, 0, 0, 0, 0, 0, 0, 0]], dtype=np.uint8)

    low = frequency_low_pass(image, cutoff=0.25)

    np.testing.assert_array_equal(low, [[159, 77, 0, 0, 32, 0, 0, 77]])


@pytest.mark.parametrize(
    "operation", [frequency_low_pass, frequency_high_pass], ids=["passa-baixa", "passa-alta"]
)
def test_frequency_filters_process_bgr_channels_independently(operation):
    blue = np.tile(np.array([180, 100, 20, 100], dtype=np.uint8), (5, 2))
    green = np.full_like(blue, 60)
    red = np.arange(40, dtype=np.uint8).reshape(5, 8) * 3
    image = np.stack((blue, green, red), axis=-1)
    original = image.copy()

    result = operation(image, cutoff=0.2)

    for channel in range(3):
        expected = operation(image[:, :, channel], cutoff=0.2)
        np.testing.assert_array_equal(result[:, :, channel], expected)
    np.testing.assert_array_equal(image, original)
    assert result.dtype == np.uint8
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize(
    "operation", [frequency_low_pass, frequency_high_pass], ids=["passa-baixa", "passa-alta"]
)
@pytest.mark.parametrize(
    ("cutoff", "error"),
    [
        (-0.01, ValueError),
        (0.75, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
        ("0.2", TypeError),
    ],
)
def test_frequency_filters_reject_invalid_cutoffs(operation, cutoff, error):
    image = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(error, match="frequência de corte"):
        operation(image, cutoff=cutoff)
