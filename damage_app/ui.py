from __future__ import annotations

from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

try:
    from .inference import DamagePipeline
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from damage_app.inference import DamagePipeline


class DamageDetectionUI:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Car Damage Detection")
        self.root.geometry("1400x760")
        self.root.minsize(1100, 650)

        self.pipeline = DamagePipeline()
        self.input_photo: ImageTk.PhotoImage | None = None
        self.output_photo: ImageTk.PhotoImage | None = None

        self._build_layout()

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root, padding=16)
        container.pack(fill="both", expand=True)

        header = ttk.Frame(container)
        header.pack(fill="x")

        ttk.Label(
            header,
            text="Scratch and Dent Segmentation",
            font=("Segoe UI", 18, "bold"),
        ).pack(side="left")

        ttk.Button(
            header,
            text="Select Image",
            command=self._select_and_process_image,
        ).pack(side="right")

        self.status_var = tk.StringVar(
            value="Choose a car image to run both models in parallel."
        )
        ttk.Label(
            container,
            textvariable=self.status_var,
            font=("Segoe UI", 10),
            foreground="#334155",
        ).pack(fill="x", pady=(10, 12))

        panels = ttk.Frame(container)
        panels.pack(fill="both", expand=True)
        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)
        panels.rowconfigure(0, weight=1)

        self.input_panel = self._make_image_panel(panels, "Input Image", 0)
        self.output_panel = self._make_image_panel(panels, "Detected + Segmented Output", 1)

    def _make_image_panel(self, parent: ttk.Frame, title: str, column: int) -> ttk.Label:
        frame = ttk.LabelFrame(parent, text=title, padding=10)
        frame.grid(row=0, column=column, padx=8, pady=4, sticky="nsew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        panel = ttk.Label(frame, anchor="center")
        panel.grid(row=0, column=0, sticky="nsew")
        return panel

    def _select_and_process_image(self) -> None:
        image_path = filedialog.askopenfilename(
            title="Choose input image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("All files", "*.*"),
            ],
        )
        if not image_path:
            return

        self.status_var.set("Running scratch and dent models in parallel...")
        self.root.update_idletasks()

        try:
            result = self.pipeline.run(image_path)
        except Exception as exc:
            messagebox.showerror("Inference error", str(exc))
            self.status_var.set("Inference failed. Check model files and dependencies.")
            return

        self.input_photo = self._fit_image(result["input_path"])
        self.output_photo = self._fit_image(result["output_path"])
        self.input_panel.configure(image=self.input_photo)
        self.output_panel.configure(image=self.output_photo)

        scratch_count = result["summary"].get("scratch", 0)
        dent_count = result["summary"].get("dent", 0)
        self.status_var.set(
            f"Done. Scratch: {scratch_count}, Dent: {dent_count}. "
            f"Saved: {Path(result['output_path']).name}"
        )

    def _fit_image(self, image_path: str | Path) -> ImageTk.PhotoImage:
        image = Image.open(image_path)
        panel_width = max(self.root.winfo_width() // 2 - 60, 420)
        panel_height = max(self.root.winfo_height() - 180, 320)
        preview = image.copy()
        preview.thumbnail((panel_width, panel_height))
        return ImageTk.PhotoImage(preview)


def launch_ui() -> None:
    root = tk.Tk()
    DamageDetectionUI(root)
    root.mainloop()


if __name__ == "__main__":
    launch_ui()
