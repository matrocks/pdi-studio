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
        staging.rename(destination)
