import tkinter as tk
from functools import partial
from pathlib import Path
from tkinter import filedialog, messagebox
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from pdi.core.color_ops import convert_color, equalize_histogram, split_channels
from pdi.core.frequency_ops import frequency_high_pass, frequency_low_pass
from pdi.core.geometry_ops import zoom
from pdi.core.morphology_ops import morph_close, morph_open
from pdi.core.point_ops import adjust_brightness_contrast, binarize, gamma_transform, log_transform
from pdi.core.spatial_ops import canny_edges, spatial_high_pass, spatial_low_pass
from pdi.gui import processing
from pdi.gui.app import PDIStudio


@pytest.fixture
def app():
    try:
        root = tk.Tk()
    except tk.TclError as error:
        if "display" in str(error).lower():
            pytest.skip(f"Tk precisa de uma sessão gráfica: {error}")
        raise

    try:
        window = PDIStudio(root)
        root.update()
        yield window
    finally:
        root.destroy()


@pytest.fixture
def loaded_image(app, monkeypatch, tmp_path):
    source = tmp_path / "entrada.png"
    expected = Image.new("RGB", (1200, 800), "tomato")
    expected.putpixel((0, 0), (12, 34, 56))
    expected.save(source)
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **kwargs: str(source))
    app.load_image()
    app.root.update()
    return expected


@pytest.mark.parametrize("action", ["save_image", "reset_image"])
def test_actions_warn_when_no_image_is_loaded(app, monkeypatch, action):
    warning = Mock()
    save_dialog = Mock()
    monkeypatch.setattr(messagebox, "showwarning", warning)
    monkeypatch.setattr(filedialog, "asksaveasfilename", save_dialog)

    getattr(app, action)()

    warning.assert_called_once_with("Sem imagem", "Carregue uma imagem primeiro.", parent=app.root)
    save_dialog.assert_not_called()


def test_resize_changes_preview_and_save_keeps_original_pixels(
    app, loaded_image, monkeypatch, tmp_path
):
    toolbar = app.root.winfo_children()[0]
    buttons = toolbar.winfo_children()
    assert [button["text"] for button in buttons] == ["Carregar Imagem", "Salvar", "Resetar"]
    assert app._preview_photo is not None
    initial_width = app._preview_photo.width()

    app.root.geometry("540x360")
    app.root.update()

    assert app._preview_photo is not None
    assert 0 < app._preview_photo.width() < initial_width < loaded_image.width
    assert app._preview_photo.height() <= app._preview_area.winfo_height()

    destination = tmp_path / "saida.png"
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kwargs: str(destination))
    buttons[1].invoke()

    with Image.open(destination) as saved:
        assert saved.size == loaded_image.size
        assert saved.tobytes() == loaded_image.tobytes()


def test_reset_restores_original_pixels(app, loaded_image):
    assert app._current_image is not None
    app._current_image.putpixel((0, 0), (0, 0, 0))

    app.reset_image()

    assert app._current_image is not app._original_image
    assert app._current_image.tobytes() == loaded_image.tobytes()


def test_invalid_file_leaves_current_image_in_place(app, loaded_image, monkeypatch, tmp_path):
    invalid = tmp_path / "invalida.png"
    invalid.write_bytes(b"arquivo invalido")
    error = Mock()
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **kwargs: str(invalid))
    monkeypatch.setattr(messagebox, "showerror", error)

    app.load_image()

    error.assert_called_once()
    assert app._current_image.tobytes() == loaded_image.tobytes()


def test_cancelled_file_dialogs_leave_current_image_in_place(app, loaded_image, monkeypatch):
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **kwargs: "")
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kwargs: "")
    before = app._current_image

    app.load_image()
    app.save_image()

    assert app._current_image is before


def test_save_failure_preserves_existing_file(app, loaded_image, monkeypatch, tmp_path):
    destination = tmp_path / "saida.png"
    destination.write_bytes(b"conteudo anterior")
    error = Mock()
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **kwargs: str(destination))
    monkeypatch.setattr(messagebox, "showerror", error)

    def fail_save(self, path):
        Path(path).write_bytes(b"gravacao parcial")
        raise OSError("Falha de gravação")

    monkeypatch.setattr(Image.Image, "save", fail_save)
    app.save_image()

    error.assert_called_once_with("Erro ao salvar", "Falha de gravação", parent=app.root)
    assert destination.read_bytes() == b"conteudo anterior"


@pytest.fixture
def editable_image(app, monkeypatch, tmp_path):
    pixels = np.empty((9, 12, 3), dtype=np.uint8)
    pixels[:, :6] = [12, 70, 200]
    pixels[:, 6:] = [250, 168, 60]
    pixels[0, 0] = [18, 55, 100]
    source = tmp_path / "cores.png"
    Image.fromarray(pixels).save(source)
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **kwargs: str(source))
    app.load_image()
    return pixels


def _invoke_menu(app, group, action):
    bar = app.root.nametowidget(app.root["menu"])
    submenu = app.root.nametowidget(bar.entrycget(group, "menu"))
    submenu.invoke(action)


@pytest.mark.parametrize(
    ("group", "label", "operation", "parameters"),
    [
        ("Ajustes", "Binarização…", binarize, {"threshold": 120}),
        ("Ajustes", "Brilho e contraste…", adjust_brightness_contrast,
         {"brightness": -15, "contrast": 1.4}),
        ("Ajustes", "Gama…", gamma_transform, {"gamma": 1.4}),
        ("Ajustes", "Transformação logarítmica", log_transform, {}),
        ("Ajustes", "Zoom…", zoom, {"factor": 1.5}),
        ("Cores e histograma", "Converter para cinza", partial(convert_color, target="GRAY"), {}),
        ("Cores e histograma", "Equalizar histograma", equalize_histogram, {}),
        ("Filtros", "Passa-baixa espacial…", spatial_low_pass, {"kernel_size": 3}),
        ("Filtros", "Passa-alta espacial…", spatial_high_pass, {"kernel_size": 3}),
        ("Filtros", "Passa-baixa em frequência…", frequency_low_pass, {"cutoff": 0.2}),
        ("Filtros", "Passa-alta em frequência…", frequency_high_pass, {"cutoff": 0.2}),
        ("Filtros", "Canny…", canny_edges, {"low_threshold": 25, "high_threshold": 75}),
        ("Operações", "Abertura…", morph_open, {"kernel_size": 3}),
        ("Operações", "Fechamento…", morph_close, {"kernel_size": 3}),
    ],
)
def test_menu_applies_filters_with_the_core_color_order(
    app, editable_image, monkeypatch, group, label, operation, parameters
):
    monkeypatch.setattr(processing, "ask_parameters", lambda *_args: parameters)

    _invoke_menu(app, group, label)

    filtered = operation(editable_image[:, :, ::-1].copy(), **parameters)
    expected = filtered if filtered.ndim == 2 else filtered[:, :, ::-1]
    np.testing.assert_array_equal(np.asarray(app._current_image), expected)
    np.testing.assert_array_equal(np.asarray(app._original_image), editable_image)


def test_save_and_reset_after_binarization_and_zoom(app, editable_image, monkeypatch, tmp_path):
    answers = iter(({"threshold": 127}, {"factor": 2.0}))
    edited_file = tmp_path / "editada.png"
    reset_file = tmp_path / "resetada.png"
    destinations = iter((edited_file, reset_file))
    monkeypatch.setattr(processing, "ask_parameters", lambda *_args: next(answers))
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **_kwargs: str(next(destinations)))

    _invoke_menu(app, "Ajustes", "Binarização…")
    _invoke_menu(app, "Ajustes", "Zoom…")
    buttons = app.root.winfo_children()[0].winfo_children()
    buttons[1].invoke()
    buttons[2].invoke()
    buttons[1].invoke()

    with Image.open(edited_file) as edited, Image.open(reset_file) as reset:
        assert edited.mode == "L"
        assert edited.size == (24, 18)
        assert edited.getpixel((0, 0)) == 0
        assert edited.getpixel((23, 17)) == 255
        np.testing.assert_array_equal(np.asarray(reset), editable_image)


def test_processing_warns_before_requesting_parameters_without_an_image(app, monkeypatch):
    warning = Mock()
    ask = Mock()
    monkeypatch.setattr(messagebox, "showwarning", warning)
    monkeypatch.setattr(processing, "ask_parameters", ask)

    _invoke_menu(app, "Ajustes", "Binarização…")

    warning.assert_called_once_with("Sem imagem", "Carregue uma imagem primeiro.", parent=app.root)
    ask.assert_not_called()


@pytest.mark.parametrize("parameters", [None, {"kernel_size": 4}], ids=["cancelar", "erro"])
def test_processing_cancellation_or_invalid_parameter_keeps_the_image(
    app, editable_image, monkeypatch, parameters
):
    before = app._current_image
    error = Mock()
    monkeypatch.setattr(processing, "ask_parameters", lambda *_args: parameters)
    monkeypatch.setattr(messagebox, "showerror", error)

    _invoke_menu(app, "Filtros", "Passa-baixa espacial…")

    assert app._current_image is before
    assert error.call_count == (parameters is not None)


@pytest.mark.parametrize(("label", "operation"), [("AND…", np.bitwise_and), ("OR…", np.bitwise_or)])
def test_logical_menu_loads_the_second_image(
    app, editable_image, monkeypatch, tmp_path, label, operation
):
    second = np.full_like(editable_image, 85)
    filename = tmp_path / "segunda.png"
    Image.fromarray(second).save(filename)
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **_kwargs: str(filename))

    _invoke_menu(app, "Operações", label)

    np.testing.assert_array_equal(np.asarray(app._current_image), operation(editable_image, second))


def test_logical_menu_reports_incompatible_images(app, editable_image, monkeypatch, tmp_path):
    filename = tmp_path / "menor.png"
    Image.new("RGB", (3, 3)).save(filename)
    error = Mock()
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **_kwargs: str(filename))
    monkeypatch.setattr(messagebox, "showerror", error)

    _invoke_menu(app, "Operações", "OR…")

    assert "dimensões e canais" in error.call_args.args[1]
    np.testing.assert_array_equal(np.asarray(app._current_image), editable_image)


@pytest.mark.parametrize("space", ["RGB", "HSV"])
def test_channel_inspector_can_apply_a_single_channel(app, editable_image, monkeypatch, space):
    chooser = Mock(return_value=0)
    monkeypatch.setattr(processing, "choose_channel", chooser)

    _invoke_menu(app, "Cores e histograma", f"Canais {space}…")

    expected = split_channels(editable_image[:, :, ::-1].copy(), space=space)[0]
    assert chooser.call_args.args[1] == f"Canais {space}"
    assert app._current_image.mode == "L"
    np.testing.assert_array_equal(np.asarray(app._current_image), expected)


def test_histogram_opens_a_canvas_and_keeps_the_image(app, editable_image):
    before = app._current_image

    _invoke_menu(app, "Cores e histograma", "Histograma…")
    app.root.update()

    (window,) = [widget for widget in app.root.winfo_children() if isinstance(widget, tk.Toplevel)]
    assert window.title() == "Histograma"
    assert any(isinstance(widget, tk.Canvas) for widget in window.winfo_children())
    assert app._current_image is before


def test_grayscale_edit_preserves_png_transparency(app, monkeypatch, tmp_path):
    source = tmp_path / "transparente.png"
    destination = tmp_path / "cinza.png"
    image = Image.new("RGBA", (2, 1), (255, 0, 0, 120))
    image.putpixel((1, 0), (0, 255, 0, 40))
    image.save(source)
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **_kwargs: str(source))
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **_kwargs: str(destination))
    app.load_image()

    _invoke_menu(app, "Cores e histograma", "Converter para cinza")
    app.save_image()

    with Image.open(destination) as saved:
        assert saved.mode == "LA"
        np.testing.assert_array_equal(np.asarray(saved), [[[76, 120], [150, 40]]])


def test_sixteen_bit_png_has_a_preview_and_saves_with_its_original_depth(app, monkeypatch, tmp_path):
    source = tmp_path / "cinza-16bits.png"
    destination = tmp_path / "copia-16bits.png"
    pixels = np.tile(np.array([0, 32768, 65535], dtype=np.uint16), (10, 1400))
    Image.fromarray(pixels).save(source)
    monkeypatch.setattr(filedialog, "askopenfilename", lambda **_kwargs: str(source))
    monkeypatch.setattr(filedialog, "asksaveasfilename", lambda **_kwargs: str(destination))

    app.load_image()
    app.root.update()
    app.save_image()

    assert app._preview_photo is not None
    assert app._preview_photo.width() < pixels.shape[1]
    with Image.open(destination) as saved:
        np.testing.assert_array_equal(np.asarray(saved), pixels)

    monkeypatch.setattr(processing, "ask_parameters", lambda *_args: {"gamma": 1.0})
    _invoke_menu(app, "Ajustes", "Gama…")
    np.testing.assert_array_equal(np.asarray(app._current_image)[0, :3], [0, 128, 255])
