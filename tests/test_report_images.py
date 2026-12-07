import os
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pdi.core.morphology_ops import morph_close, morph_open
from pdi.exports import staged_directory

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "generate_report_images.py"
EXPECTED = {
    "00_entrada.png",
    "01_binarizacao.png",
    "02_brilho_contraste.png",
    "03_cinza.png",
    "03_rgb.png",
    "03_rgb_r.png",
    "03_rgb_g.png",
    "03_rgb_b.png",
    "03_hsv_h.png",
    "03_hsv_s.png",
    "03_hsv_v.png",
    "04_histograma.png",
    "05_gama.png",
    "05_logaritmico.png",
    "06_equalizacao.png",
    "07_passa_baixa_espacial.png",
    "07_passa_alta_espacial.png",
    "08_passa_baixa_frequencia.png",
    "08_passa_alta_frequencia.png",
    "09_canny.png",
    "10_segunda_imagem.png",
    "10_and.png",
    "10_or.png",
    "11_abertura.png",
    "11_fechamento.png",
    "12_zoom.png",
}


def _run_script(workdir, *arguments):
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["PYTHONPATH"] = str(ROOT / "src")
    env.setdefault("MPLCONFIGDIR", str(workdir / "matplotlib"))
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, arguments)],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def _pixels(filename):
    with Image.open(filename) as image:
        return np.array(image)


def test_cli_generates_all_figures_without_a_display(tmp_path):
    rows, cols = np.indices((8, 12))
    pixels = np.stack((cols * 20, rows * 30, (rows + cols) * 11), axis=-1).astype(np.uint8)
    input_path = tmp_path / "imagem de entrada.png"
    Image.fromarray(pixels).save(input_path)
    output = tmp_path / "figuras do relatório"
    output.mkdir()

    result = _run_script(tmp_path, input_path, "--output-dir", output)

    assert result.returncode == 0, result.stderr
    assert "26 figuras PNG" in result.stdout
    assert {file.name for file in output.iterdir()} == EXPECTED
    for path in output.iterdir():
        with Image.open(path) as image:
            assert image.format == "PNG"
            image.verify()

    second = pixels[:, ::-1, :]
    np.testing.assert_array_equal(_pixels(output / "00_entrada.png"), pixels)
    np.testing.assert_array_equal(_pixels(output / "03_rgb.png"), pixels)
    np.testing.assert_array_equal(_pixels(output / "03_rgb_r.png"), pixels[:, :, 0])
    np.testing.assert_array_equal(_pixels(output / "10_segunda_imagem.png"), second)
    np.testing.assert_array_equal(_pixels(output / "10_and.png"), np.bitwise_and(pixels, second))
    np.testing.assert_array_equal(_pixels(output / "10_or.png"), np.bitwise_or(pixels, second))
    mask = _pixels(output / "01_binarizacao.png")
    np.testing.assert_array_equal(_pixels(output / "11_abertura.png"), morph_open(mask, kernel_size=3))
    np.testing.assert_array_equal(
        _pixels(output / "11_fechamento.png"), morph_close(mask, kernel_size=3)
    )
    assert _pixels(output / "12_zoom.png").shape == (12, 18, 3)
    assert _pixels(output / "04_histograma.png").shape[:2] == (648, 1080)


def test_cli_uses_the_default_directory_and_the_core_input_depth(tmp_path):
    pixels = np.tile(np.array([0, 32768, 65535], dtype=np.uint16), (5, 1))
    input_path = tmp_path / "original.png"
    Image.fromarray(pixels).save(input_path)

    result = _run_script(tmp_path, input_path.name)

    assert result.returncode == 0, result.stderr
    output = tmp_path / "saidas" / "relatorio"
    np.testing.assert_array_equal(_pixels(input_path), pixels)
    np.testing.assert_array_equal(_pixels(output / "00_entrada.png")[0], [0, 128, 255])
    assert _pixels(output / "03_rgb.png").shape == (5, 3, 3)


def test_cli_rejects_an_invalid_image_without_publishing_a_directory(tmp_path):
    input_path = tmp_path / "invalida.png"
    input_path.write_text("arquivo inválido", encoding="utf-8")
    output = tmp_path / "figuras"

    result = _run_script(tmp_path, input_path, "--output-dir", output)

    assert result.returncode == 1
    assert "Erro ao gerar figuras" in result.stderr
    assert not output.exists()


def test_cli_keeps_existing_files_in_the_output_directory(tmp_path):
    output = tmp_path / "figuras"
    output.mkdir()
    input_path = output / "00_entrada.png"
    Image.new("RGB", (4, 4), "red").save(input_path)
    original = input_path.read_bytes()

    result = _run_script(tmp_path, input_path, "--output-dir", output)

    assert result.returncode == 1
    assert "pasta de saída nova ou vazia" in result.stderr
    assert input_path.read_bytes() == original
    assert list(output.iterdir()) == [input_path]


def test_failed_export_leaves_no_partial_figures(tmp_path, monkeypatch):
    input_path = tmp_path / "entrada.png"
    output = tmp_path / "figuras"
    Image.new("RGB", (8, 12), "red").save(input_path)
    generate = runpy.run_path(str(SCRIPT))["generate_report_images"]
    original_save = Image.Image.save

    def fail_after_the_first_export(self, filename, *args, **kwargs):
        if Path(filename).name == "01_binarizacao.png":
            raise OSError("Falha de gravação simulada")
        return original_save(self, filename, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", fail_after_the_first_export)

    with pytest.raises(OSError, match="Falha de gravação simulada"):
        generate(input_path, output)

    assert list(tmp_path.iterdir()) == [input_path]


@pytest.mark.parametrize("fail_retry", [False, True], ids=["publica", "restaura-pasta-vazia"])
def test_publish_when_rename_requires_an_absent_destination(tmp_path, monkeypatch, fail_retry):
    output = tmp_path / "figuras"
    output.mkdir()
    original_rename = Path.rename

    def rename_like_windows(source, destination):
        if destination.exists():
            raise FileExistsError("O destino já existe")
        if fail_retry:
            raise PermissionError("Falha simulada ao publicar")
        return original_rename(source, destination)

    monkeypatch.setattr(Path, "rename", rename_like_windows)

    def export():
        with staged_directory(output) as staging:
            (staging / "resultado.txt").write_text("resultado", encoding="utf-8")

    if fail_retry:
        with pytest.raises(PermissionError, match="Falha simulada"):
            export()
        assert output.is_dir()
        assert list(output.iterdir()) == []
    else:
        export()
        assert (output / "resultado.txt").read_text(encoding="utf-8") == "resultado"
    assert list(tmp_path.iterdir()) == [output]


def test_publish_preserves_a_file_added_to_the_destination_during_export(tmp_path):
    output = tmp_path / "figuras"
    output.mkdir()
    existing = output / "existente.txt"

    with pytest.raises(OSError):
        with staged_directory(output) as staging:
            (staging / "resultado.txt").write_text("resultado", encoding="utf-8")
            existing.write_text("existente", encoding="utf-8")

    assert existing.read_text(encoding="utf-8") == "existente"
    assert list(output.iterdir()) == [existing]
    assert list(tmp_path.iterdir()) == [output]
