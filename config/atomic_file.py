"""Publish an already-written file using an atomic replacement."""

from pathlib import Path
from time import sleep


def replace_file(source: Path, destination: Path) -> None:
    # A short Windows denial can clear without changing either snapshot.
    for delay in (0.01, 0.02, 0.04, None):
        try:
            source.replace(destination)
            return
        except PermissionError as exc:
            if delay is None or getattr(exc, "winerror", None) not in (5, 32):
                raise
            sleep(delay)
