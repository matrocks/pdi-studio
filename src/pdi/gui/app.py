import tkinter as tk
from pathlib import Path
from tempfile import TemporaryDirectory
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

from pdi.gui.image_io import choose_image, preview_copy
from pdi.gui.processing import Processing, install_processing_menu
from pdi.image_io import read_image


class PDIStudio:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("PDI Studio")
        self.root.geometry("900x600")
        self.root.minsize(400, 280)

        self._original_image: Image.Image | None = None
        self._current_image: Image.Image | None = None
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._preview_job: str | None = None

        toolbar = ttk.Frame(root)
        toolbar.pack(fill="x", padx=12, pady=(12, 8))
        for text, command in (
            ("Carregar Imagem", self.load_image),
            ("Salvar", self.save_image),
            ("Resetar", self.reset_image),
        ):
            ttk.Button(toolbar, text=text, command=command).pack(side="left", padx=(0, 8))

        background = "#20252d"
        self._preview_area = tk.Frame(root, background=background)
        self._preview_area.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self._preview_label = tk.Label(
            self._preview_area,
            text="Carregue uma imagem para começar.",
            background=background,
            foreground="#e9edf1",
            borderwidth=0,
        )
        self._preview_label.place(relx=0.5, rely=0.5, anchor="center")
        self._preview_area.bind("<Configure>", self._schedule_preview)
        self._preview_area.bind("<Destroy>", self._cancel_preview)
        install_processing_menu(root, self._run_processing)

    def load_image(self) -> None:
        filename = choose_image(self.root, "Carregar Imagem")
        if not filename:
            return

        try:
            original = read_image(filename)
            current = original.copy()
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            messagebox.showerror("Erro ao carregar", str(error), parent=self.root)
            return

        self._original_image = original
        self._current_image = current
        self._schedule_preview()

    def save_image(self) -> None:
        image = self._current_image
        if image is None:
            self._warn_missing_image()
            return

        filename = filedialog.asksaveasfilename(
            parent=self.root,
            title="Salvar Imagem",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", ("*.jpg", "*.jpeg"))],
        )
        if not filename:
            return

        destination = Path(filename)
        try:
            is_jpeg = destination.suffix.lower() in {".jpg", ".jpeg"}
            if is_jpeg and image.mode not in {"L", "RGB", "CMYK"}:
                image = image.convert("RGB")
            with TemporaryDirectory(dir=destination.parent) as directory:
                temporary_path = Path(directory) / destination.name
                image.save(temporary_path)
                temporary_path.replace(destination)
        except (OSError, ValueError) as error:
            messagebox.showerror("Erro ao salvar", str(error), parent=self.root)

    def reset_image(self) -> None:
        if self._original_image is None:
            self._warn_missing_image()
            return

        self._current_image = self._original_image.copy()
        self._schedule_preview()

    def _run_processing(self, action: Processing) -> None:
        source = self._current_image
        if source is None:
            self._warn_missing_image()
            return

        try:
            result = action(source)
        except (
            ValueError, TypeError, OSError, OverflowError, cv2.error, Image.DecompressionBombError
        ) as error:
            messagebox.showerror("Erro ao processar", str(error), parent=self.root)
            return

        if result is not None:
            self._current_image = result
            self._schedule_preview()

    def _warn_missing_image(self) -> None:
        messagebox.showwarning("Sem imagem", "Carregue uma imagem primeiro.", parent=self.root)

    def _schedule_preview(self, _event: tk.Event | None = None) -> None:
        if self._preview_job is None:
            self._preview_job = self._preview_area.after_idle(self._render_preview)

    def _cancel_preview(self, _event: tk.Event) -> None:
        if self._preview_job is not None:
            self._preview_area.after_cancel(self._preview_job)
            self._preview_job = None

    def _render_preview(self) -> None:
        self._preview_job = None
        if self._current_image is None:
            return

        width = max(1, self._preview_area.winfo_width() - 24)
        height = max(1, self._preview_area.winfo_height() - 24)
        preview = preview_copy(self._current_image)
        preview.thumbnail((width, height), Image.Resampling.LANCZOS)
        self._preview_photo = ImageTk.PhotoImage(preview, master=self.root)
        self._preview_label.configure(image=self._preview_photo, text="")
