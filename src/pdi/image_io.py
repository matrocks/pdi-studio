from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from pdi.core._image import Image as CoreImage
from pdi.core.color_ops import convert_color


def read_image(filename: str | Path) -> Image.Image:
    with Image.open(filename) as source:
        return ImageOps.exif_transpose(source)


def to_core(image: Image.Image) -> CoreImage:
    """Prepara uma imagem em cinza ou BGR de 8 bits para o core."""
    if image.mode.startswith("I;16"):
        pixels = np.asarray(image, dtype=np.float64)
        return np.rint(pixels * (255.0 / 65535)).astype(np.uint8)
    if image.mode in {"1", "L", "LA", "I", "F"}:
        return np.asarray(image.convert("L"))
    return np.asarray(image.convert("RGB"))[:, :, ::-1].copy()


def from_core(result: CoreImage, source: Image.Image) -> Image.Image:
    pixels = convert_color(result, target="RGB") if result.ndim == 3 else result
    return from_display_pixels(pixels, source)


def from_display_pixels(pixels: CoreImage, source: Image.Image) -> Image.Image:
    """Cria uma imagem a partir de pixels em cinza ou RGB e recupera o alfa."""
    image = Image.fromarray(pixels)
    if has_transparency(source):
        alpha = source.convert("RGBA").getchannel("A")
        if alpha.size != image.size:
            alpha = alpha.resize(image.size, Image.Resampling.BILINEAR)
        image.putalpha(alpha)
    return image


def has_transparency(image: Image.Image) -> bool:
    return "A" in image.getbands() or "transparency" in image.info
