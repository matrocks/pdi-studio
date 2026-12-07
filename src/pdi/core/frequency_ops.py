from math import hypot
from numbers import Real

import numpy as np

from pdi.core._image import Image, validate_image

_MAX_CUTOFF = hypot(0.5, 0.5)


def frequency_low_pass(image: Image, *, cutoff: float) -> Image:
    """Mantém as frequências dentro do raio de corte, em ciclos por pixel."""
    return _filter_frequency(image, cutoff=cutoff, high_pass=False)


def frequency_high_pass(image: Image, *, cutoff: float) -> Image:
    """Mostra a magnitude do sinal reconstruído com frequências fora do raio."""
    return _filter_frequency(image, cutoff=cutoff, high_pass=True)


def _filter_frequency(image: Image, *, cutoff: float, high_pass: bool) -> Image:
    validate_image(image)
    if not isinstance(cutoff, Real):
        raise TypeError("A frequência de corte deve ser um número real.")
    if not 0 <= cutoff <= _MAX_CUTOFF:
        raise ValueError("A frequência de corte deve estar entre 0 e √0,5 ciclo por pixel.")

    height, width = image.shape[:2]
    vertical = np.fft.fftshift(np.fft.fftfreq(height))
    horizontal = np.fft.fftshift(np.fft.fftfreq(width))
    radius = np.hypot(vertical[:, None], horizontal[None, :])
    # Inclui o bin no limite mesmo quando a grade arredonda um pouco acima dele.
    low_band = radius <= np.nextafter(float(cutoff), np.inf)
    mask = ~low_band if high_pass else low_band
    if image.ndim == 3:
        mask = mask[:, :, None]

    axes = (0, 1)
    spectrum = np.fft.fft2(image, axes=axes)
    spectrum = np.fft.fftshift(spectrum, axes=axes)
    spectrum *= mask
    spectrum = np.fft.ifftshift(spectrum, axes=axes)
    reconstructed = np.fft.ifft2(spectrum, axes=axes).real

    values = np.abs(reconstructed) if high_pass else reconstructed
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)
