import tkinter as tk
from tkinter import filedialog

from PIL import Image

from pdi.image_io import from_core, has_transparency, to_core


def choose_image(parent: tk.Tk, title: str) -> str:
    return filedialog.askopenfilename(
        parent=parent,
        title=title,
        filetypes=[
            ("Imagens", ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")),
            ("Todos os arquivos", "*"),
        ],
    )


def preview_copy(source: Image.Image) -> Image.Image:
    if source.mode.startswith("I;16"):
        source = from_core(to_core(source), source)
    if has_transparency(source):
        return source.convert("RGBA")
    if source.mode in {"L", "RGB"}:
        return source.copy()
    return source.convert("RGB")
