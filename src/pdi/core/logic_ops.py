import cv2

from pdi.core._image import Image, validate_image


def bitwise_and(image: Image, other: Image) -> Image:
    """Aplica AND bit a bit entre pixels e canais correspondentes."""
    _validate_pair(image, other)
    return cv2.bitwise_and(image, other)


def bitwise_or(image: Image, other: Image) -> Image:
    """Aplica OR bit a bit entre pixels e canais correspondentes."""
    _validate_pair(image, other)
    return cv2.bitwise_or(image, other)


def _validate_pair(image: Image, other: Image) -> None:
    validate_image(image)
    validate_image(other)
    if image.shape != other.shape:
        raise ValueError("As duas imagens devem ter as mesmas dimensões e canais.")
