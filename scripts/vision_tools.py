import argparse
import csv
from math import isfinite
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from pdi.core.quality import measure_quality
from pdi.core.segmentation import format_yolo_labels, segment_by_color
from pdi.exports import staged_directory
from pdi.image_io import from_core, has_transparency, read_image, to_core

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
QUALITY_COLUMNS = (
    "arquivo", "largura", "altura", "brilho_medio", "contraste_desvio_padrao",
    "variancia_laplaciano", "escura", "borrada", "erro",
)


def _read_for_analysis(path: Path) -> Image.Image:
    image = read_image(path)
    if has_transparency(image):
        background = Image.new("RGBA", image.size, "white")
        return Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")
    return image


def _run_segmentation(args: argparse.Namespace) -> None:
    source = _read_for_analysis(args.image)
    image = to_core(source)
    mask, boxes = segment_by_color(
        image,
        lower=tuple(args.lower),
        upper=tuple(args.upper),
        kernel_size=args.kernel_size,
        min_area=args.min_area,
    )
    labels = format_yolo_labels(
        boxes, width=source.width, height=source.height, class_id=args.class_id
    )

    with staged_directory(args.output_dir) as staging:
        image_path = staging / "images" / f"{args.image.stem}.png"
        label_path = staging / "labels" / f"{args.image.stem}.txt"
        image_path.parent.mkdir()
        label_path.parent.mkdir()
        exported = from_core(image, source)
        exported.save(image_path)
        label_path.write_text(labels, encoding="utf-8")
        Image.fromarray(mask).save(staging / "mascara.png")

        preview = exported.convert("RGB")
        draw = ImageDraw.Draw(preview)
        for box in boxes:
            bounds = (box.x, box.y, box.x + box.width - 1, box.y + box.height - 1)
            draw.rectangle(bounds, outline="#42e8a4", width=2)
        preview.save(staging / "caixas.png")
    print(f"Total de caixas exportadas — {len(boxes)} em {args.output_dir.resolve()}")


def _run_quality_check(args: argparse.Namespace) -> None:
    if not args.folder.is_dir():
        raise ValueError("Informe uma pasta de imagens existente.")
    if not 0 <= args.dark_threshold <= 255:
        raise ValueError("O limiar de brilho deve estar entre 0 e 255.")
    if not isfinite(args.blur_threshold) or args.blur_threshold < 0:
        raise ValueError("O limiar de nitidez deve ser finito e maior ou igual a zero.")

    paths = sorted(
        path for path in args.folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not paths:
        raise ValueError("Nenhuma imagem compatível foi encontrada na pasta.")

    failures = 0
    with staged_directory(args.output_dir) as staging:
        with (staging / "qualidade.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=QUALITY_COLUMNS)
            writer.writeheader()
            for path in paths:
                row = {"arquivo": path.relative_to(args.folder).as_posix()}
                try:
                    source = _read_for_analysis(path)
                    metrics = measure_quality(to_core(source))
                    row.update(
                        largura=source.width,
                        altura=source.height,
                        brilho_medio=metrics.mean_brightness,
                        contraste_desvio_padrao=metrics.contrast_std,
                        variancia_laplaciano=metrics.laplacian_variance,
                        escura=int(metrics.mean_brightness < args.dark_threshold),
                        borrada=int(metrics.laplacian_variance < args.blur_threshold),
                    )
                except (OSError, ValueError, cv2.error, Image.DecompressionBombError) as error:
                    row["erro"] = str(error)
                    failures += 1
                writer.writerow(row)

    csv_path = args.output_dir.resolve() / "qualidade.csv"
    print(f"Imagens analisadas — {len(paths) - failures}. Erros — {failures}. CSV em {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ferramentas de preparação de imagens do PDI Studio.")
    subcommands = parser.add_subparsers(dest="command", required=True)

    segmentation = subcommands.add_parser("segmentar", help="Segmenta por cor e gera caixas YOLO.")
    segmentation.add_argument("image", type=Path)
    segmentation.add_argument("--hsv-lower", dest="lower", type=int, nargs=3, required=True)
    segmentation.add_argument("--hsv-upper", dest="upper", type=int, nargs=3, required=True)
    segmentation.add_argument("--kernel-size", type=int, default=3, help="Janela ímpar. Padrão 3.")
    segmentation.add_argument("--min-area", type=float, default=0.0, help="Área mínima em px².")
    segmentation.add_argument("--class-id", type=int, default=0, help="Classe YOLO. Padrão 0.")
    segmentation.add_argument("--output-dir", type=Path, default=Path("saidas/segmentacao"))
    segmentation.set_defaults(run=_run_segmentation)

    quality = subcommands.add_parser("qualidade", help="Calcula métricas por imagem em um CSV.")
    quality.add_argument("folder", type=Path)
    quality.add_argument("--dark-threshold", type=float, default=60, help="Limiar de brilho.")
    quality.add_argument("--blur-threshold", type=float, default=100, help="Limiar de nitidez.")
    quality.add_argument("--output-dir", type=Path, default=Path("saidas/qualidade"))
    quality.set_defaults(run=_run_quality_check)

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, cv2.error, Image.DecompressionBombError) as error:
        parser.exit(1, f"Erro ao executar a ferramenta. {error}\n")


if __name__ == "__main__":
    main()
