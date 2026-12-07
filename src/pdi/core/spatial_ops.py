from numbers import Integral

import cv2

from pdi.core._image import Image, validate_image, validate_kernel_size
from pdi.core.color_ops import convert_color


def spatial_low_pass(image: Image, *, kernel_size: int) -> Image:
    """Suaviza a imagem com um filtro gaussiano de janela quadrada."""
    validate_image(image)
    validate_kernel_size(kernel_size)
    size = int(kernel_size)
    return cv2.GaussianBlur(
        image, (size, size), sigmaX=0, borderType=cv2.BORDER_REFLECT_101
    )


def spatial_high_pass(image: Image, *, kernel_size: int) -> Image:
    """Mostra a magnitude do resíduo entre a imagem e sua versão suavizada."""
    smoothed = spatial_low_pass(image, kernel_size=kernel_size)
    return cv2.absdiff(image, smoothed)


def canny_edges(image: Image, *, low_threshold: int, high_threshold: int) -> Image:
    """Suaviza em tons de cinza e devolve um mapa binário de bordas."""
    if not isinstance(low_threshold, Integral) or not isinstance(high_threshold, Integral):
        raise TypeError("Os limiares de Canny devem ser inteiros.")
    if not 0 <= low_threshold <= high_threshold:
        raise ValueError("Os limiares devem seguir 0 ≤ inferior ≤ superior.")

    grayscale = convert_color(image, target="GRAY")
    smoothed = spatial_low_pass(grayscale, kernel_size=3)
    return cv2.Canny(smoothed, int(low_threshold), int(high_threshold), L2gradient=True)
