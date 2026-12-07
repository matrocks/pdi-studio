import tkinter as tk
from functools import partial
from tkinter import messagebox, simpledialog, ttk

from PIL import Image, ImageTk

from pdi.core.color_ops import Histogram

Field = tuple[str, str, int | float]


def ask_parameters(
    parent: tk.Tk, title: str, fields: tuple[Field, ...]
) -> dict[str, int | float] | None:
    return _ParameterDialog(parent, title, fields).result


class _ParameterDialog(simpledialog.Dialog):
    def __init__(self, parent: tk.Tk, title: str, fields: tuple[Field, ...]) -> None:
        self.fields = fields
        self.entries: list[ttk.Entry] = []
        super().__init__(parent, title)

    def body(self, master: tk.Misc) -> ttk.Entry:
        for row, (_, label, default) in enumerate(self.fields):
            ttk.Label(master, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=5)
            entry = ttk.Entry(master, width=16)
            entry.insert(0, str(default).replace(".", ","))
            entry.grid(row=row, column=1, padx=8, pady=5)
            self.entries.append(entry)
        self.entries[0].selection_range(0, tk.END)
        return self.entries[0]

    def buttonbox(self) -> None:
        buttons = ttk.Frame(self, padding=8)
        ttk.Button(buttons, text="Aplicar", command=self.ok).pack(side="left", padx=4)
        ttk.Button(buttons, text="Cancelar", command=self.cancel).pack(side="left", padx=4)
        buttons.pack()
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)

    def validate(self) -> bool:
        values = {}
        for (key, label, default), entry in zip(self.fields, self.entries, strict=True):
            try:
                values[key] = type(default)(entry.get().strip().replace(",", "."))
            except ValueError:
                messagebox.showerror("Valor inválido", f"Verifique o campo {label}.", parent=self)
                entry.focus_set()
                return False
        self.result = values
        return True


def choose_channel(
    parent: tk.Tk,
    title: str,
    names: tuple[str, str, str],
    images: tuple[Image.Image, Image.Image, Image.Image],
    composite: Image.Image | None = None,
) -> int | None:
    window = tk.Toplevel(parent)
    window.title(title)
    window.transient(parent)
    photos = []
    selection = None

    def select(index: int) -> None:
        nonlocal selection
        selection = index
        window.destroy()

    def add_panel(label: str, image: Image.Image) -> ttk.Frame:
        panel = ttk.Frame(window, padding=8)
        panel.pack(side="left", anchor="n")
        ttk.Label(panel, text=label).pack(pady=(0, 6))
        preview = image.copy()
        preview.thumbnail((150, 160), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(preview, master=window)
        photos.append(photo)
        ttk.Label(panel, image=photo).pack()
        return panel

    if composite is not None:
        add_panel("RGB", composite)
    for index, (label, image) in enumerate(zip(names, images, strict=True)):
        panel = add_panel(label, image)
        ttk.Button(panel, text="Aplicar canal", command=partial(select, index)).pack(pady=6)

    window.bind("<Escape>", lambda _event: window.destroy())
    window.wait_visibility()
    window.grab_set()
    window.wait_window()
    return selection


def show_histogram(parent: tk.Tk, histogram: Histogram) -> None:
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    from pdi.figures import histogram_figure

    window = tk.Toplevel(parent)
    window.title("Histograma")
    canvas = FigureCanvasTkAgg(histogram_figure(histogram), master=window)
    canvas.draw()
    canvas.get_tk_widget().pack(fill="both", expand=True)
