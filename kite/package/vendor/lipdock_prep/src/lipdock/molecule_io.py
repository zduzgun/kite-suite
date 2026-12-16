"""Unicode-safe molecular file output with no implicit overwrite.

RDKit receives a Python stream, never a filesystem path. Python handles the
Windows Unicode pathname. Coordinates, stereochemistry and scoring are not
modified here. The caller owns creation of the output directory.
"""
from contextlib import contextmanager
from os import PathLike
from pathlib import Path
from typing import Iterator

from rdkit import Chem


@contextmanager
def open_sdf_writer(path: str | PathLike[str]) -> Iterator[Chem.SDWriter]:
    """Create an SDF exclusively and close both writer and stream on exit.

    Exclusive creation also protects against races after an exists() check.
    UTF-8 is used for text properties; filesystem names are not re-encoded.
    """
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        with Chem.SDWriter(stream) as writer:
            yield writer
