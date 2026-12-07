import tkinter as tk
from collections.abc import Callable
from functools import partial
from typing import Literal

from PIL import Image

from pdi.core._image import Image as CoreImage
from pdi.core.color_ops import compute_histogram, convert_color, equalize_histogram, split_channels
from pdi.core.frequency_ops import frequency_high_pass, frequency_low_pass
from pdi.core.geometry_ops import zoom
from pdi.core.logic_ops import bitwise_and, bitwise_or
from pdi.core.morphology_ops import morph_close, morph_open
from pdi.core.point_ops import adjust_brightness_contrast, binarize, gamma_transform, log_transform
from pdi.core.spatial_ops import canny_edges, spatial_high_pass, spatial_low_pass
from pdi.gui.image_io import choose_image
from pdi.gui.views import Field, ask_parameters, choose_channel, show_histogram
from pdi.image_io import from_core, read_image, to_core

Processing = Callable[[Image.Image], Image.Image | None]
CoreFilter = Callable[..., CoreImage]


def install_processing_menu(root: tk.Tk, run: Callable[[Processing], None]) -> None:
    menu = tk.Menu(root, tearoff=False)

    def group(title: str, *items: tuple[str, Processing]) -> None:
        submenu = tk.Menu(menu, tearoff=False)
        for label, action in items:
            submenu.add_command(label=label, command=partial(run, action))
        menu.add_cascade(label=title, menu=submenu)

    def filtered(title: str, operation: CoreFilter, *fields: Field) -> tuple[str, Processing]:
        label = f"{title}…" if fields else title
        return label, partial(_apply_filter, root, title, operation, fields)

    spatial_window = ("kernel_size", "Janela quadrada (ímpar)", 5)
    frequency_cutoff = ("cutoff", "Corte (ciclos/pixel)", 0.15)
    morphology_window = ("kernel_size", "Janela quadrada (ímpar)", 3)

    group(
        "Ajustes",
        filtered("Binarização", binarize, ("threshold", "Limiar (0–255)", 127)),
        filtered(
            "Brilho e contraste",
            adjust_brightness_contrast,
            ("brightness", "Brilho (−255 a 255)", 20),
            ("contrast", "Fator de contraste", 1.2),
        ),
        filtered("Gama", gamma_transform, ("gamma", "Expoente gama", 0.7)),
        filtered("Transformação logarítmica", log_transform),
        filtered("Zoom", zoom, ("factor", "Fator de escala", 1.5)),
    )
    group(
        "Cores e histograma",
        filtered("Converter para cinza", partial(convert_color, target="GRAY")),
        ("Canais RGB…", partial(_inspect_channels, root, "RGB")),
        ("Canais HSV…", partial(_inspect_channels, root, "HSV")),
        ("Histograma…", partial(_inspect_histogram, root)),
        filtered("Equalizar histograma", equalize_histogram),
    )
    group(
        "Filtros",
        filtered("Passa-baixa espacial", spatial_low_pass, spatial_window),
        filtered("Passa-alta espacial", spatial_high_pass, spatial_window),
        filtered("Passa-baixa em frequência", frequency_low_pass, frequency_cutoff),
        filtered("Passa-alta em frequência", frequency_high_pass, frequency_cutoff),
        filtered(
            "Canny", canny_edges,
            ("low_threshold", "Limiar inferior", 50),
            ("high_threshold", "Limiar superior", 150),
        ),
    )
    group(
        "Operações",
        ("AND…", partial(_combine_images, root, bitwise_and)),
        ("OR…", partial(_combine_images, root, bitwise_or)),
        filtered("Abertura", morph_open, morphology_window),
        filtered("Fechamento", morph_close, morphology_window),
    )
    root.configure(menu=menu)


def _apply_filter(
    root: tk.Tk,
    title: str,
    operation: CoreFilter,
    fields: tuple[Field, ...],
    source: Image.Image,
) -> Image.Image | None:
    parameters = ask_parameters(root, title, fields) if fields else {}
    if parameters is None:
        return None
    return from_core(operation(to_core(source), **parameters), source)


def _combine_images(
    root: tk.Tk, operation: Callable[[CoreImage, CoreImage], CoreImage], source: Image.Image
) -> Image.Image | None:
    filename = choose_image(root, "Carregar segunda imagem")
    if not filename:
        return None
    other = read_image(filename)
    return from_core(operation(to_core(source), to_core(other)), source)


def _inspect_channels(
    root: tk.Tk, space: Literal["RGB", "HSV"], source: Image.Image
) -> Image.Image | None:
    image = to_core(source)
    planes = split_channels(image, space=space)
    first, second, third = (Image.fromarray(plane) for plane in planes)
    if space == "RGB":
        names = ("R · Vermelho", "G · Verde", "B · Azul")
        composite = Image.fromarray(convert_color(image, target="RGB"))
    else:
        names = ("H · Matiz", "S · Saturação", "V · Valor")
        composite = None

    selection = choose_channel(root, f"Canais {space}", names, (first, second, third), composite)
    return from_core(planes[selection], source) if selection is not None else None


def _inspect_histogram(root: tk.Tk, source: Image.Image) -> None:
    show_histogram(root, compute_histogram(to_core(source)))
