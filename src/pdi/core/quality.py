from dataclasses import dataclass

import cv2
import numpy as np

from pdi.core._image import Image
from pdi.core.color_ops import convert_color


@dataclass(frozen=True)
class QualityMetrics:
    mean_brightness: float
    contrast_std: float
    laplacian_variance: float


def measure_quality(image: Image) -> QualityMetrics:
    """Mede brilho, contraste e nitidez sobre a imagem em tons de cinza."""
    grayscale = convert_color(image, target="GRAY")
    laplacian = cv2.Laplacian(grayscale, cv2.CV_64F)
    return QualityMetrics(
        mean_brightness=float(np.mean(grayscale)),
        contrast_std=float(np.std(grayscale)),
        laplacian_variance=float(np.var(laplacian)),
    )
