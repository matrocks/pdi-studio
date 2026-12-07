from numbers import Real

import cv2

from pdi.core._image import Image, validate_image

_MAX_DIMENSION = 2**31 - 1


def zoom(image: Image, *, factor: float) -> Image:
    """Redimensiona a imagem e devolve pelo menos um pixel em cada eixo."""
    validate_image(image)
    if not isinstance(factor, Real):
        raise TypeError("O fator de zoom deve ser um número real.")

    height, width = image.shape[:2]
    if not 0 < factor <= _MAX_DIMENSION / max(height, width):
        raise ValueError("O fator de zoom deve ser positivo e gerar dimensões válidas.")

    scale = float(factor)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_width, new_height), interpolation=interpolation)
