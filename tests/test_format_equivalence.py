"""Every structure function must give the same answer for mmCIF and PDB.

This exists because of a silent failure. Boltz-2 returns mmCIF, which the
pipeline correctly stored -- and then the app called ``su.bfactors()`` on it.
That function slices fixed-width PDB columns, so it returned an empty list and
the Fold tab displayed "Mean confidence 0.0" for a structure whose real mean
was 0.859. No exception, no warning, just a wrong number on screen.

The lesson is not "fix bfactors". It is that introducing a second input format
silently broke every function that assumed the first one. So this module pins
the invariant for all of them: given the same structure in either format, the
answers agree.
"""

from __future__ import annotations

import numpy as np
import pytest

import structure_utils as su

#: The same four residues, written both ways. Coordinates, residue names,
#: chain and B-factors are identical; only the serialisation differs.
AS_PDB = (
    "ATOM      1  N   MET A   1      10.000  10.000  10.000  1.00 70.10           N\n"
    "ATOM      2  CA  MET A   1      11.000  10.000  10.000  1.00 88.50           C\n"
    "ATOM      3  C   MET A   1      12.000  10.000  10.000  1.00 70.10           C\n"
    "ATOM      4  CA  LYS A   2      13.500  12.000  10.000  1.00 92.20           C\n"
    "ATOM      5  CA  THR A   3      12.200  15.100  13.400  1.00 42.00           C\n"
    "ATOM      6  CA  GLY A   4      16.800  13.400  11.900  1.00 55.00           C\n"
    "HETATM    7  C1  LIG A 101      21.000  21.000  21.000  1.00 25.00           C\n"
    "END\n"
)

AS_MMCIF = """data_same_structure
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 N N MET A 1 10.000 10.000 10.000 1.00 70.10
ATOM 2 C CA MET A 1 11.000 10.000 10.000 1.00 88.50
ATOM 3 C C MET A 1 12.000 10.000 10.000 1.00 70.10
ATOM 4 C CA LYS A 2 13.500 12.000 10.000 1.00 92.20
ATOM 5 C CA THR A 3 12.200 15.100 13.400 1.00 42.00
ATOM 6 C CA GLY A 4 16.800 13.400 11.900 1.00 55.00
HETATM 7 C C1 LIG A 101 21.000 21.000 21.000 1.00 25.00
#
"""


class TestFormatEquivalence:
    def test_bfactors_agree(self):
        # The exact failure that showed "0.0" in the app.
        assert su.bfactors(AS_MMCIF) == su.bfactors(AS_PDB) == [88.5, 92.2, 42.0, 55.0]

    def test_mean_bfactor_agrees(self):
        assert su.mean_bfactor(AS_MMCIF) == pytest.approx(su.mean_bfactor(AS_PDB))
        assert su.mean_bfactor(AS_MMCIF) > 0

    def test_coords_agree(self):
        from_cif = su.coords_from_block(AS_MMCIF)
        from_pdb = su.coords_from_block(AS_PDB)
        assert from_cif.shape == from_pdb.shape == (7, 3)
        assert np.abs(from_cif - from_pdb).max() == pytest.approx(0.0)

    def test_atom_record_counts_agree(self):
        cif = su.atom_records_only(AS_MMCIF, "A")
        pdb = su.atom_records_only(AS_PDB, "A")
        assert cif.count("ATOM") == pdb.count("ATOM") == 6
        # The ligand is excluded from the receptor either way.
        assert "HETATM" not in cif and "HETATM" not in pdb

    def test_hetatm_extraction_agrees(self):
        cif = su.extract_hetatm(AS_MMCIF, "LIG", "A")
        pdb = su.extract_hetatm(AS_PDB, "LIG", "A")
        assert cif.count("HETATM") == pdb.count("HETATM") == 1

    def test_pocket_extraction_agrees(self):
        reference = su.coords_from_block(su.extract_hetatm(AS_PDB, "LIG", "A"))
        cif = su.extract_pocket(AS_MMCIF, reference, radius=13.0, chain="A")
        pdb = su.extract_pocket(AS_PDB, reference, radius=13.0, chain="A")
        assert cif.count("ATOM") == pdb.count("ATOM")

    def test_truncation_agrees(self):
        cif = su.truncate_to_residues(AS_MMCIF, 2)
        pdb = su.truncate_to_residues(AS_PDB, 2)
        assert cif.count("ATOM") == pdb.count("ATOM")

    def test_superposition_agrees(self):
        cif = su.ca_superimpose(AS_PDB, AS_MMCIF)
        pdb = su.ca_superimpose(AS_PDB, AS_PDB)
        assert cif.n_atoms == pdb.n_atoms == 4
        assert cif.rmsd == pytest.approx(pdb.rmsd, abs=1e-6)

    def test_transform_agrees(self):
        shift = su.Superposition(
            rotation=np.eye(3),
            translation=np.array([1.0, 0.0, 0.0]),
            rmsd=0.0,
            n_atoms=4,
        )
        from_cif = su.coords_from_block(su.transform_pdb(AS_MMCIF, shift))
        from_pdb = su.coords_from_block(su.transform_pdb(AS_PDB, shift))
        assert np.abs(from_cif - from_pdb).max() == pytest.approx(0.0, abs=1e-3)


class TestNoSilentEmptyResults:
    """mmCIF input must never produce a quietly empty answer.

    An empty list from a structure that plainly has atoms is the shape of the
    original bug, so assert against it directly rather than only comparing the
    two formats.
    """

    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(lambda t: su.bfactors(t), id="bfactors"),
            pytest.param(lambda t: su.coords_from_block(t), id="coords"),
            pytest.param(lambda t: su.atom_records_only(t), id="atom_records"),
        ],
    )
    def test_mmcif_input_returns_something(self, call):
        assert len(call(AS_MMCIF)) > 0
