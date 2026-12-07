from numbers import Integral

import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


def validate_image(image: Image) -> None:
    """Valida uma imagem de 8 bits em tons de cinza ou BGR."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("A imagem deve ser um array NumPy do tipo uint8.")

    is_grayscale = image.ndim == 2
    is_bgr = image.ndim == 3 and image.shape[2] == 3
    if image.size == 0 or not (is_grayscale or is_bgr):
        raise ValueError("A imagem deve ter pixels e formato H×W ou H×W×3.")


def remap_intensities(image: Image, values: NDArray[np.float64]) -> Image:
    """Limita e arredonda uma tabela de 256 saídas antes de aplicá-la."""
    table = np.rint(np.clip(values, 0, 255)).astype(np.uint8)
    return table[image]


def validate_kernel_size(kernel_size: int) -> None:
    """Valida o tamanho de uma janela quadrada com centro definido."""
    if not isinstance(kernel_size, Integral):
        raise TypeError("O tamanho da janela deve ser um número inteiro.")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("O tamanho da janela deve ser positivo e ímpar.")
