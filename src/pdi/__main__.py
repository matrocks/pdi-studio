import tkinter as tk

from pdi.gui.app import PDIStudio


def main() -> None:
    root = tk.Tk()
    PDIStudio(root)
    root.mainloop()


if __name__ == "__main__":
    main()
