import argparse
from pathlib import Path

import cv2
from PIL import Image, ImageOps

from pdi.core._image import Image as CoreImage
from pdi.core.color_ops import compute_histogram, convert_color, equalize_histogram, split_channels
from pdi.core.frequency_ops import frequency_high_pass, frequency_low_pass
from pdi.core.geometry_ops import zoom
from pdi.core.logic_ops import bitwise_and, bitwise_or
from pdi.core.morphology_ops import morph_close, morph_open
from pdi.core.point_ops import adjust_brightness_contrast, binarize, gamma_transform, log_transform
from pdi.core.spatial_ops import canny_edges, spatial_high_pass, spatial_low_pass
from pdi.exports import staged_directory
from pdi.image_io import from_core, from_display_pixels, read_image, to_core


def generate_report_images(input_path: Path, output_dir: Path) -> int:
    """Gera as figuras e publica a pasta quando todas estiverem prontas."""
    with staged_directory(output_dir) as staging:
        _export_images(read_image(input_path), staging)
        count = len(list(staging.glob("*.png")))
    return count


def _export_images(original: Image.Image, directory: Path) -> None:
    image = to_core(original)

    def save(name: str, result: CoreImage) -> None:
        from_core(result, original).save(directory / f"{name}.png")

    save("00_entrada", image)
    binary = binarize(image, threshold=127)
    save("01_binarizacao", binary)
    save("02_brilho_contraste", adjust_brightness_contrast(image, brightness=20, contrast=1.2))

    save("03_cinza", convert_color(image, target="GRAY"))
    rgb = convert_color(image, target="RGB")
    from_display_pixels(rgb, original).save(directory / "03_rgb.png")
    for space, labels in (("RGB", "rgb"), ("HSV", "hsv")):
        for label, plane in zip(labels, split_channels(image, space=space), strict=True):
            save(f"03_{space.lower()}_{label}", plane)

    _save_histogram(image, directory / "04_histograma.png")

    save("05_gama", gamma_transform(image, gamma=0.7))
    save("05_logaritmico", log_transform(image))
    save("06_equalizacao", equalize_histogram(image))
    save("07_passa_baixa_espacial", spatial_low_pass(image, kernel_size=5))
    save("07_passa_alta_espacial", spatial_high_pass(image, kernel_size=5))
    save("08_passa_baixa_frequencia", frequency_low_pass(image, cutoff=0.15))
    save("08_passa_alta_frequencia", frequency_high_pass(image, cutoff=0.15))
    save("09_canny", canny_edges(image, low_threshold=50, high_threshold=150))

    mirrored = ImageOps.mirror(original)
    other = to_core(mirrored)
    from_core(other, mirrored).save(directory / "10_segunda_imagem.png")
    save("10_and", bitwise_and(image, other))
    save("10_or", bitwise_or(image, other))
    save("11_abertura", morph_open(binary, kernel_size=3))
    save("11_fechamento", morph_close(binary, kernel_size=3))
    save("12_zoom", zoom(image, factor=1.5))


def _save_histogram(image: CoreImage, destination: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from pdi.figures import histogram_figure

    figure = histogram_figure(compute_histogram(image))
    FigureCanvasAgg(figure)
    figure.savefig(destination, dpi=180)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera as figuras PNG dos 12 itens de PDI.")
    parser.add_argument("image", type=Path, help="Arquivo de imagem de entrada.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("saidas/relatorio"),
        help="Pasta de saída nova ou vazia. O padrão é saidas/relatorio.",
    )
    args = parser.parse_args()

    try:
        count = generate_report_images(args.image, args.output_dir)
    except (OSError, ValueError, cv2.error, Image.DecompressionBombError) as error:
        parser.exit(1, f"Erro ao gerar figuras: {error}\n")
    print(f"{count} figuras PNG gravadas em {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
