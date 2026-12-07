import csv
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from pdi.core.quality import QualityMetrics, measure_quality
from pdi.core.segmentation import BoundingBox, format_yolo_labels, segment_by_color
from pdi.core.spatial_ops import spatial_low_pass

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "vision_tools.py"


def _run_script(workdir, *arguments):
    env = os.environ.copy()
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    env["PYTHONPATH"] = str(ROOT / "src")
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, arguments)],
        cwd=workdir, env=env, capture_output=True, text=True, timeout=30,
    )


def test_mask_wraps_the_hue_and_removes_noise_and_small_holes():
    hsv = np.zeros((24, 32, 3), dtype=np.uint8)
    hsv[3:10, 2:11] = [178, 255, 255]
    hsv[12:20, 20:28] = [4, 255, 255]
    hsv[6, 6] = [0, 0, 0]
    hsv[11, 13] = [0, 255, 255]
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    mask, boxes = segment_by_color(image, lower=(170, 120, 80), upper=(10, 255, 255))

    assert boxes == (BoundingBox(2, 3, 9, 7), BoundingBox(20, 12, 8, 8))
    assert mask[6, 6] == 255
    assert mask[11, 13] == 0


def test_segmentation_filters_boxes_by_contour_area():
    image = np.zeros((15, 15, 3), dtype=np.uint8)
    image[2:4, 2:4, 2] = 255
    image[7:13, 7:13, 2] = 255

    mask, boxes = segment_by_color(
        image, lower=(0, 100, 100), upper=(10, 255, 255), kernel_size=1, min_area=4
    )

    assert mask[2, 2] == 255
    assert boxes == (BoundingBox(7, 7, 6, 6),)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [((180, 120, 80), (10, 255, 255)), ((0, 200, 80), (10, 100, 255))],
)
def test_segmentation_rejects_invalid_hsv_ranges(lower, upper):
    image = np.zeros((3, 3, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        segment_by_color(image, lower=lower, upper=upper)


def test_yolo_labels_reject_a_box_outside_the_image():
    with pytest.raises(ValueError, match="dentro da imagem"):
        format_yolo_labels((BoundingBox(8, 2, 4, 4),), width=10, height=10, class_id=0)


def test_segmentation_cli_exports_a_paired_image_and_normalized_yolo_labels(tmp_path):
    pixels = np.full((12, 20, 3), 230, dtype=np.uint8)
    pixels[2:8, 4:10] = [255, 0, 0]
    source = tmp_path / "peça vermelha.png"
    Image.fromarray(pixels).save(source)

    result = _run_script(
        tmp_path, "segmentar", source, "--hsv-lower", 170, 120, 80,
        "--hsv-upper", 10, 255, 255, "--class-id", 2,
    )

    assert result.returncode == 0, result.stderr
    assert "Total de caixas exportadas — 1" in result.stdout
    directory = tmp_path / "saidas" / "segmentacao"
    with Image.open(directory / "images" / "peça vermelha.png") as exported:
        np.testing.assert_array_equal(np.asarray(exported), pixels)
    label = (directory / "labels" / "peça vermelha.txt").read_text(encoding="utf-8")
    class_id, *coordinates = label.split()
    assert class_id == "2"
    assert list(map(float, coordinates)) == pytest.approx([0.35, 5 / 12, 0.3, 0.5])
    with Image.open(directory / "mascara.png") as mask:
        assert np.count_nonzero(np.asarray(mask)) == 36
    assert (directory / "caixas.png").is_file()


def test_fully_transparent_colors_do_not_create_yolo_boxes(tmp_path):
    source = tmp_path / "transparente.png"
    Image.new("RGBA", (8, 8), (255, 0, 0, 0)).save(source)
    output = tmp_path / "figuras"

    result = _run_script(
        tmp_path, "segmentar", source, "--hsv-lower", 170, 120, 80,
        "--hsv-upper", 10, 255, 255, "--output-dir", output,
    )

    assert result.returncode == 0, result.stderr
    assert (output / "labels" / "transparente.txt").read_text(encoding="utf-8") == ""
    with Image.open(output / "images" / "transparente.png") as exported:
        assert exported.getpixel((0, 0)) == (255, 255, 255)


def test_quality_metrics_on_a_uniform_grayscale_image():
    image = np.full((8, 8), 40, dtype=np.uint8)

    assert measure_quality(image) == QualityMetrics(40.0, 0.0, 0.0)


def test_blurring_reduces_the_variance_of_the_laplacian():
    image = np.tile(np.array([40, 220], dtype=np.uint8), (10, 5))
    smoothed = spatial_low_pass(image, kernel_size=5)

    sharp = measure_quality(image)
    blurred = measure_quality(smoothed)

    assert sharp.mean_brightness == blurred.mean_brightness == 130
    assert sharp.contrast_std > blurred.contrast_std
    assert sharp.laplacian_variance > blurred.laplacian_variance


def test_quality_cli_keeps_valid_rows_when_one_image_cannot_be_read(tmp_path):
    folder = tmp_path / "imagens"
    nested = folder / "lote"
    nested.mkdir(parents=True)
    Image.new("L", (8, 8), 10).save(folder / "escura.png")
    Image.new("L", (8, 8), 170).save(folder / "uniforme.png")
    sharp = np.tile(np.array([60, 220], dtype=np.uint8), (8, 4))
    Image.fromarray(sharp).save(nested / "nítida.PNG")
    (folder / "invalida.png").write_text("arquivo corrompido", encoding="utf-8")
    (folder / "anotacoes.txt").write_text("ignorar", encoding="utf-8")

    result = _run_script(tmp_path, "qualidade", folder)

    assert result.returncode == 0, result.stderr
    assert "Imagens analisadas — 3. Erros — 1." in result.stdout
    filename = tmp_path / "saidas" / "qualidade" / "qualidade.csv"
    with filename.open(encoding="utf-8", newline="") as stream:
        rows = {row["arquivo"]: row for row in csv.DictReader(stream)}
    assert set(rows) == {"escura.png", "uniforme.png", "lote/nítida.PNG", "invalida.png"}
    assert rows["escura.png"]["escura"] == rows["escura.png"]["borrada"] == "1"
    assert rows["uniforme.png"]["escura"] == "0"
    assert rows["uniforme.png"]["borrada"] == "1"
    assert rows["lote/nítida.PNG"]["escura"] == rows["lote/nítida.PNG"]["borrada"] == "0"
    assert float(rows["lote/nítida.PNG"]["contraste_desvio_padrao"]) == 80
    assert rows["invalida.png"]["erro"]
    assert rows["invalida.png"]["variancia_laplaciano"] == ""
