from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module_name",
    ["cv2", "numpy", "matplotlib.backends.backend_tkagg", "PIL.Image"],
)
def test_runtime_dependency_imports(module_name: str) -> None:
    import_module(module_name)


def test_tcl_interpreter_runs_without_a_window() -> None:
    from tkinter import Tcl

    interpreter = Tcl()
    assert interpreter.eval("expr {1 + 1}") == "2"


def test_project_packages_are_importable() -> None:
    import_module("pdi.core")
    import_module("pdi.gui")
