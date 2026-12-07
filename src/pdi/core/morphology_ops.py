import cv2

from pdi.core._image import Image, validate_image, validate_kernel_size


def morph_open(image: Image, *, kernel_size: int) -> Image:
    """Aplica erosão seguida de dilatação com uma janela quadrada."""
    return _morphology(image, kernel_size=kernel_size, operation=cv2.MORPH_OPEN)


def morph_close(image: Image, *, kernel_size: int) -> Image:
    """Aplica dilatação seguida de erosão com uma janela quadrada."""
    return _morphology(image, kernel_size=kernel_size, operation=cv2.MORPH_CLOSE)


def _morphology(image: Image, *, kernel_size: int, operation: int) -> Image:
    validate_image(image)
    validate_kernel_size(kernel_size)
    size = int(kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    return cv2.morphologyEx(image, operation, kernel)
