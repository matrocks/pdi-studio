from matplotlib.figure import Figure

from pdi.core.color_ops import Histogram


def histogram_figure(histogram: Histogram) -> Figure:
    figure = Figure(figsize=(6, 3.6), layout="constrained")
    axes = figure.add_subplot()
    colors = {"GRAY": "#3b4252", "R": "#b42b32", "G": "#21723a", "B": "#235eb5"}
    for name, counts in histogram.items():
        axes.step(range(256), counts, where="mid", color=colors[name], label=name)
    axes.set(xlim=(0, 255), xlabel="Intensidade", ylabel="Número de pixels")
    if len(histogram) > 1:
        axes.legend()
    return figure
