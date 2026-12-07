import numpy as np
import pytest

from pdi.core.spatial_ops import spatial_high_pass, spatial_low_pass


def test_low_pass_spreads_an_impulse_using_gaussian_weights():
    image = np.zeros((5, 5), dtype=np.uint8)
    image[2, 2] = 160

    result = spatial_low_pass(image, kernel_size=3)

    expected = np.zeros_like(image)
    expected[1:4, 1:4] = [[10, 20, 10], [20, 40, 20], [10, 20, 10]]
    np.testing.assert_array_equal(result, expected)


def test_low_pass_reflects_without_repeating_the_border_pixel():
    image = np.array([[80, 0, 0, 0]], dtype=np.uint8)

    result = spatial_low_pass(image, kernel_size=3)

    np.testing.assert_array_equal(result, [[40, 20, 0, 0]])


def test_high_pass_retains_both_sides_of_an_edge():
    image = np.array([[0, 0, 0, 200, 200, 200]], dtype=np.uint8)

    result = spatial_high_pass(image, kernel_size=3)

    np.testing.assert_array_equal(result, [[0, 0, 50, 50, 0, 0]])


@pytest.mark.parametrize("shape", [(1, 1), (4, 7, 3)], ids=["cinza-1px", "bgr"])
@pytest.mark.parametrize(
    ("operation", "expected_value"),
    [(spatial_low_pass, 90), (spatial_high_pass, 0)],
    ids=["passa-baixa", "passa-alta"],
)
def test_spatial_filters_on_a_constant_image(shape, operation, expected_value):
    image = np.full(shape, 90, dtype=np.uint8)

    result = operation(image, kernel_size=3)

    np.testing.assert_array_equal(result, np.full(shape, expected_value, dtype=np.uint8))


def test_a_unit_kernel_keeps_pixels_and_has_zero_high_pass_response():
    image = np.array([[45, 120, 200]], dtype=np.uint8)

    smoothed = spatial_low_pass(image, kernel_size=1)
    details = spatial_high_pass(image, kernel_size=1)

    np.testing.assert_array_equal(smoothed, image)
    np.testing.assert_array_equal(details, np.zeros_like(image))
    assert not np.shares_memory(smoothed, image)


@pytest.mark.parametrize(
    "operation", [spatial_low_pass, spatial_high_pass], ids=["passa-baixa", "passa-alta"]
)
def test_spatial_filters_process_bgr_channels_independently(operation):
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    image[2, 3, 0] = 160
    image[:, :, 1] = 70
    image[:, 3:, 2] = 200
    original = image.copy()

    result = operation(image, kernel_size=5)

    for channel in range(3):
        expected = operation(image[:, :, channel], kernel_size=5)
        np.testing.assert_array_equal(result[:, :, channel], expected)
    np.testing.assert_array_equal(image, original)
    assert result.dtype == np.uint8
    assert not np.shares_memory(result, image)


@pytest.mark.parametrize(
    "operation", [spatial_low_pass, spatial_high_pass], ids=["passa-baixa", "passa-alta"]
)
@pytest.mark.parametrize(
    ("kernel_size", "error"),
    [(-3, ValueError), (0, ValueError), (2, ValueError), (3.0, TypeError)],
)
def test_spatial_filters_reject_invalid_kernel_sizes(operation, kernel_size, error):
    image = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(error, match="tamanho da janela"):
        operation(image, kernel_size=kernel_size)
