from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from pdi.core._image import Image, remap_intensities, validate_image

Histogram = dict[str, NDArray[np.int64]]


def convert_color(image: Image, *, target: Literal["GRAY", "RGB", "HSV"]) -> Image:
    """Converte uma entrada em cinza ou BGR para o espaço solicitado."""
    validate_image(image)
    if target == "GRAY":
        if image.ndim == 2:
            return image.copy()
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if target == "RGB":
        code = cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB
        return cv2.cvtColor(image, code)
    if target == "HSV":
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    raise ValueError("O destino deve ser GRAY, RGB ou HSV.")


def split_channels(image: Image, *, space: Literal["RGB", "HSV"]) -> tuple[Image, Image, Image]:
    """Devolve três canais 2D na ordem R, G, B ou H, S, V."""
    if space not in ("RGB", "HSV"):
        raise ValueError("A decomposição deve usar RGB ou HSV.")
    first, second, third = cv2.split(convert_color(image, target=space))
    return first, second, third


def compute_histogram(image: Image) -> Histogram:
    """Conta as ocorrências das 256 intensidades de cada canal."""
    validate_image(image)
    if image.ndim == 2:
        return {"GRAY": _count_intensities(image)}
    return {
        "R": _count_intensities(image[:, :, 2]),
        "G": _count_intensities(image[:, :, 1]),
        "B": _count_intensities(image[:, :, 0]),
    }


def equalize_histogram(image: Image) -> Image:
    """Equaliza os tons de cinza ou o canal Y de uma imagem colorida."""
    validate_image(image)
    if image.ndim == 2:
        return _equalize_grayscale(image)

    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    luma = ycrcb[:, :, 0]
    equalized = _equalize_grayscale(luma)
    if np.array_equal(luma, equalized):
        return image.copy()
    ycrcb[:, :, 0] = equalized
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _count_intensities(channel: Image) -> NDArray[np.int64]:
    return np.bincount(channel.ravel(), minlength=256).astype(np.int64, copy=False)


def _equalize_grayscale(grayscale: Image) -> Image:
    cumulative = np.cumsum(_count_intensities(grayscale))
    first_count = cumulative[cumulative > 0][0]
    total = cumulative[-1]
    if first_count == total:
        return grayscale.copy()

    values = 255.0 * (cumulative - first_count) / (total - first_count)
    return remap_intensities(grayscale, values)
