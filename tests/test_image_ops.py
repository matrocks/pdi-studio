import numpy as np
import pytest

from pdi.core.geometry_ops import zoom
from pdi.core.logic_ops import bitwise_and, bitwise_or
from pdi.core.morphology_ops import morph_close, morph_open
from pdi.core.spatial_ops import canny_edges


def test_canny_keeps_a_thin_edge_when_the_gradient_passes_the_upper_threshold():
    image = np.zeros((7, 8), dtype=np.uint8)
    image[:, 4:] = 200

    detected = canny_edges(image, low_threshold=25, high_threshold=75)
    suppressed = canny_edges(image, low_threshold=25, high_threshold=1000)

    assert detected.dtype == np.uint8
    assert set(np.unique(detected)) == {0, 255}
    assert np.all(np.count_nonzero(detected[:, 3:5], axis=1) == 1)
    assert np.count_nonzero(detected) == image.shape[0]
    np.testing.assert_array_equal(suppressed, np.zeros_like(image))


def test_canny_converts_bgr_to_a_grayscale_edge_map():
    image = np.zeros((7, 8, 3), dtype=np.uint8)
    image[:, 4:, 2] = 255
    grayscale = np.zeros((7, 8), dtype=np.uint8)
    grayscale[:, 4:] = 76

    result = canny_edges(image, low_threshold=30, high_threshold=150)

    expected = canny_edges(grayscale, low_threshold=30, high_threshold=150)
    assert np.any(expected)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("low", "high", "error"),
    [(-1, 50, ValueError), (50, 20, ValueError), (2.5, 50, TypeError), (20, "50", TypeError)],
)
def test_canny_rejects_invalid_thresholds(low, high, error):
    image = np.zeros((3, 3), dtype=np.uint8)

    with pytest.raises(error, match="limiares"):
        canny_edges(image, low_threshold=low, high_threshold=high)


@pytest.mark.parametrize("shape", [(2, 3), (1, 2, 3)], ids=["cinza", "bgr"])
@pytest.mark.parametrize(
    ("operation", "expected"),
    [(bitwise_and, [0, 136, 15, 0, 0, 0]), (bitwise_or, [255, 238, 255, 255, 255, 0])],
    ids=["and", "or"],
)
def test_bitwise_operations_apply_to_corresponding_bits(shape, operation, expected):
    first = np.array([0, 170, 255, 240, 85, 0], dtype=np.uint8).reshape(shape)
    second = np.array([255, 204, 15, 15, 170, 0], dtype=np.uint8).reshape(shape)

    result = operation(first, second)

    np.testing.assert_array_equal(result, np.array(expected).reshape(shape))
    assert result.dtype == np.uint8


@pytest.mark.parametrize("operation", [bitwise_and, bitwise_or], ids=["and", "or"])
@pytest.mark.parametrize("other_shape", [(3, 4), (3, 3, 3)], ids=["dimensoes", "canais"])
def test_bitwise_operations_reject_incompatible_images(operation, other_shape):
    image = np.zeros((3, 3), dtype=np.uint8)
    other = np.zeros(other_shape, dtype=np.uint8)

    with pytest.raises(ValueError, match="dimensões e canais"):
        operation(image, other)


def test_opening_removes_a_bright_isolated_pixel():
    expected = np.zeros((9, 9), dtype=np.uint8)
    expected[2:5, 2:5] = 255
    image = expected.copy()
    image[7, 7] = 255

    result = morph_open(image, kernel_size=3)

    np.testing.assert_array_equal(result, expected)
    assert image[7, 7] == 255


def test_closing_fills_a_small_dark_hole():
    expected = np.zeros((9, 9), dtype=np.uint8)
    expected[2:7, 2:7] = 255
    image = expected.copy()
    image[4, 4] = 0

    result = morph_close(image, kernel_size=3)

    np.testing.assert_array_equal(result, expected)
    assert image[4, 4] == 0


@pytest.mark.parametrize("operation", [morph_open, morph_close], ids=["abertura", "fechamento"])
def test_morphology_processes_bgr_channels_independently(operation):
    image = np.full((7, 7, 3), 25, dtype=np.uint8)
    image[1:6, 1:6, 0] = 120
    image[3, 3, 0] = 25
    image[3, 3, 2] = 180

    result = operation(image, kernel_size=3)

    for channel in range(3):
        expected = operation(image[:, :, channel], kernel_size=3)
        np.testing.assert_array_equal(result[:, :, channel], expected)


@pytest.mark.parametrize("operation", [morph_open, morph_close], ids=["abertura", "fechamento"])
def test_morphology_rejects_even_window_sizes(operation):
    image = np.zeros((5, 5), dtype=np.uint8)

    with pytest.raises(ValueError, match="positivo e ímpar"):
        operation(image, kernel_size=4)


def test_zoom_enlarges_with_bilinear_interpolation():
    image = np.array([[0, 100], [200, 240]], dtype=np.uint8)

    result = zoom(image, factor=2.0)

    assert result.shape == (4, 4)
    assert result[0, 0] == 0
    assert result[-1, -1] == 240
    assert result[1, 1] == 71


def test_zoom_reduces_by_averaging_the_source_area():
    image = np.array([[0, 100], [200, 240]], dtype=np.uint8)

    result = zoom(image, factor=0.5)

    np.testing.assert_array_equal(result, [[135]])
    assert result.dtype == np.uint8


def test_zoom_preserves_bgr_and_at_least_one_pixel_per_axis():
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    image[:] = [0, 80, 210]

    result = zoom(image, factor=0.01)

    np.testing.assert_array_equal(result, [[[0, 80, 210]]])


@pytest.mark.parametrize(
    ("factor", "error"),
    [
        (0, ValueError),
        (-0.5, ValueError),
        (np.inf, ValueError),
        (np.nan, ValueError),
        (1e20, ValueError),
        ("2", TypeError),
    ],
)
def test_zoom_rejects_invalid_factors(factor, error):
    image = np.zeros((2, 3), dtype=np.uint8)

    with pytest.raises(error, match="fator de zoom"):
        zoom(image, factor=factor)
