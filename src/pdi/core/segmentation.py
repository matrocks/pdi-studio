from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import cv2

from pdi.core._image import Image
from pdi.core.color_ops import convert_color
from pdi.core.morphology_ops import morph_close, morph_open

HSV = tuple[int, int, int]


@dataclass(frozen=True)
class BoundingBox:
    x: int
    y: int
    width: int
    height: int


def segment_by_color(
    image: Image,
    *,
    lower: HSV,
    upper: HSV,
    kernel_size: int = 3,
    min_area: float = 0.0,
) -> tuple[Image, tuple[BoundingBox, ...]]:
    """Gera uma máscara HSV limpa e as caixas dos contornos externos."""
    lower = _check_hsv(lower)
    upper = _check_hsv(upper)
    if lower[1] > upper[1] or lower[2] > upper[2]:
        raise ValueError("Os mínimos de S e V devem ser menores ou iguais aos máximos.")
    if not isinstance(min_area, Real) or not isfinite(min_area) or min_area < 0:
        raise ValueError("A área mínima do contorno deve ser finita e maior ou igual a zero.")

    hsv = convert_color(image, target="HSV")
    if lower[0] <= upper[0]:
        mask = cv2.inRange(hsv, lower, upper)
    else:
        # O matiz é circular. Intervalos como 170 a 10 passam pelo zero.
        high = cv2.inRange(hsv, lower, (179, upper[1], upper[2]))
        low = cv2.inRange(hsv, (0, lower[1], lower[2]), upper)
        mask = cv2.bitwise_or(high, low)

    mask = morph_open(mask, kernel_size=kernel_size)
    mask = morph_close(mask, kernel_size=kernel_size)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [
        BoundingBox(*cv2.boundingRect(contour))
        for contour in contours
        if cv2.contourArea(contour) >= min_area
    ]
    boxes.sort(key=lambda box: (box.y, box.x, box.height, box.width))
    return mask, tuple(boxes)


def format_yolo_labels(
    boxes: tuple[BoundingBox, ...], *, width: int, height: int, class_id: int
) -> str:
    """Escreve uma linha por caixa, com centro, largura e altura normalizados."""
    if not isinstance(class_id, Integral) or class_id < 0:
        raise ValueError("O ID de classe deve ser um inteiro a partir de zero.")
    if width <= 0 or height <= 0:
        raise ValueError("A imagem deve ter largura e altura positivas.")

    lines = []
    for box in boxes:
        fits_width = 0 <= box.x < box.x + box.width <= width
        fits_height = 0 <= box.y < box.y + box.height <= height
        if not (fits_width and fits_height):
            raise ValueError("As caixas devem ter área positiva e caber dentro da imagem.")
        center_x = (box.x + box.width / 2) / width
        center_y = (box.y + box.height / 2) / height
        lines.append(
            f"{class_id} {center_x:.10f} {center_y:.10f} "
            f"{box.width / width:.10f} {box.height / height:.10f}\n"
        )
    return "".join(lines)


def _check_hsv(values: HSV) -> HSV:
    maximums = (179, 255, 255)
    if len(values) != len(maximums) or any(
        not isinstance(value, Integral) or not 0 <= value <= maximum
        for value, maximum in zip(values, maximums)
    ):
        raise ValueError("Informe H entre 0 e 179 e S e V entre 0 e 255, em valores inteiros.")
    hue, saturation, value = values
    return int(hue), int(saturation), int(value)
