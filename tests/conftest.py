"""Shared fixtures. Nothing here touches the network."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Make the project modules importable without installing the project.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import Settings  # noqa: E402


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings with a fake key, instant retries and a tmp results dir."""
    return Settings(
        api_key="test-key-not-real",
        results_dir=tmp_path / "results",
        data_dir=tmp_path / "data",
        max_retries=3,
        backoff_base=1.0,
        total_deadline=30.0,
        request_timeout=5.0,
    )


@pytest.fixture
def no_sleep():
    """A sleep replacement so retry/poll tests run instantly."""
    calls: list[float] = []

    def _sleep(seconds: float) -> None:
        calls.append(seconds)

    _sleep.calls = calls  # type: ignore[attr-defined]
    return _sleep


#: A minimal but structurally valid PDB fragment: four residues with CA atoms,
#: plus a water and a two-atom ligand so HETATM handling can be exercised.
#:
#: The CA atoms are deliberately **non-collinear and non-coplanar**. For a
#: collinear set the optimal superposition rotation is degenerate -- many
#: rotations give zero RMSD -- so a collinear fixture cannot test that
#: self-superposition recovers the identity rotation.
MINI_PDB = """\
ATOM      1  N   MET A   1      10.000  10.000  10.000  1.00 85.50           N
ATOM      2  CA  MET A   1      11.000  10.000  10.000  1.00 85.50           C
ATOM      3  C   MET A   1      12.000  10.000  10.000  1.00 85.50           C
ATOM      4  O   MET A   1      13.000  10.000  10.000  1.00 85.50           O
ATOM      5  N   LYS A   2      11.000  12.000  10.000  1.00 70.25           N
ATOM      6  CA  LYS A   2      13.500  12.000  10.000  1.00 70.25           C
ATOM      7  C   LYS A   2      13.000  12.000  10.000  1.00 70.25           C
ATOM      8  O   LYS A   2      14.000  12.000  10.000  1.00 70.25           O
ATOM      9  N   THR A   3      12.000  14.000  10.000  1.00 42.00           N
ATOM     10  CA  THR A   3      12.200  15.100  13.400  1.00 42.00           C
ATOM     11  C   THR A   3      14.000  14.000  10.000  1.00 42.00           C
ATOM     12  O   THR A   3      15.000  14.000  10.000  1.00 42.00           O
ATOM     13  N   GLY A   4      13.000  16.000  10.000  1.00 55.00           N
ATOM     14  CA  GLY A   4      16.800  13.400  11.900  1.00 55.00           C
ATOM     15  C   GLY A   4      15.000  16.000  10.000  1.00 55.00           C
ATOM     16  O   GLY A   4      16.000  16.000  10.000  1.00 55.00           O
HETATM   17  O   HOH A 101      20.000  20.000  20.000  1.00 30.00           O
HETATM   18  C1  LIG A 102      21.000  21.000  21.000  1.00 25.00           C
HETATM   19  C2  LIG A 102      22.000  21.000  21.000  1.00 25.00           C
END
"""


@pytest.fixture
def mini_pdb() -> str:
    return MINI_PDB
