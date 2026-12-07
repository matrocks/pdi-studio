from math import isfinite
from numbers import Integral, Real

import cv2
import numpy as np

from pdi.core._image import Image, remap_intensities, validate_image

_INTENSITIES = np.arange(256, dtype=np.float64)


def binarize(image: Image, *, threshold: int) -> Image:
    """Marca com 255 os pixels acima do limiar e com 0 os demais."""
    validate_image(image)
    if not isinstance(threshold, Integral):
        raise TypeError("O limiar deve ser um número inteiro.")
    if not 0 <= threshold <= 255:
        raise ValueError("O limiar deve estar entre 0 e 255.")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    _, binary = cv2.threshold(grayscale, int(threshold), 255, cv2.THRESH_BINARY)
    return binary


def adjust_brightness_contrast(image: Image, *, brightness: int, contrast: float) -> Image:
    """Multiplica pelo contraste, soma o brilho e limita a saída a 8 bits."""
    validate_image(image)
    if not isinstance(brightness, Integral):
        raise TypeError("O brilho deve ser um número inteiro.")
    if not -255 <= brightness <= 255:
        raise ValueError("O brilho deve estar entre -255 e 255.")
    if not isinstance(contrast, Real):
        raise TypeError("O contraste deve ser um número real.")
    if not isfinite(contrast) or contrast < 0:
        raise ValueError("O contraste deve ser finito e maior ou igual a zero.")

    # Um produto que excede o alcance de float64 será limitado a 255.
    with np.errstate(over="ignore"):
        values = _INTENSITIES * float(contrast) + int(brightness)
    return remap_intensities(image, values)


def gamma_transform(image: Image, *, gamma: float) -> Image:
    """Eleva a intensidade normalizada ao expoente gama."""
    validate_image(image)
    if not isinstance(gamma, Real):
        raise TypeError("O gama deve ser um número real.")
    if not isfinite(gamma) or gamma <= 0:
        raise ValueError("O gama deve ser finito e maior que zero.")

    values = 255.0 * (_INTENSITIES / 255.0) ** float(gamma)
    return remap_intensities(image, values)


def log_transform(image: Image) -> Image:
    """Expande as baixas intensidades com um logaritmo escalado a 8 bits."""
    validate_image(image)
    values = 255.0 * (np.log1p(_INTENSITIES) / np.log(256.0))
    return remap_intensities(image, values)
