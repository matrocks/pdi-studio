from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def staged_directory(destination: Path) -> Iterator[Path]:
    """Publica um conjunto de arquivos depois de concluir todas as gravações."""
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError("Escolha uma pasta de saída nova ou vazia.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".pdi-exportacao-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "arquivos"
        staging.mkdir()
        yield staging
        try:
            staging.rename(destination)
        except FileExistsError:
            if destination.is_symlink() or not destination.is_dir():
                raise
            # No Windows, o destino precisa estar ausente até para trocar uma pasta vazia.
            destination.rmdir()
            try:
                staging.rename(destination)
            except OSError:
                if not destination.exists() and not destination.is_symlink():
                    destination.mkdir(exist_ok=True)
                raise
