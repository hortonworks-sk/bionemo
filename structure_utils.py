"""Structure handling: PDB record surgery, superposition and pose RMSD.

Deliberately offline and pure -- no network, no file IO -- so every function
here is unit-testable. Fetching from RCSB belongs to the pipeline, not to this
module.

Two things in here carry real scientific weight and are easy to get wrong:

* **Superposition residue matching.** The sequence we fold is derived from
  SEQRES and covers all 333 residues; the crystal structure is missing whatever
  was disordered, and numbers its residues in EGFR's own numbering (~695+), not
  from 1. Matching CA atoms by position or by residue id would silently pair up
  the wrong residues, so we align the two sequences first and pair only aligned
  positions.

* **Pose RMSD must not re-align.** ``rdMolAlign.GetBestRMS`` superimposes before
  measuring, which would flatter a badly placed pose into looking correct. We
  use ``CalcRMS``, which measures in place, and we move ESMFold-frame poses into
  the crystal frame with the protein superposition transform first.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser, Superimposer
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB.Structure import Structure
from Bio.SeqUtils import seq1
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign

RDLogger.DisableLog("rdApp.*")

_PARSER = PDBParser(QUIET=True)


@dataclass(frozen=True)
class Superposition:
    """Result of superimposing a mobile structure onto a reference."""

    rotation: np.ndarray
    translation: np.ndarray
    rmsd: float
    n_atoms: int

    def apply(self, coords: np.ndarray) -> np.ndarray:
        """Apply the transform, using Bio.PDB's convention: ``X @ R + t``."""
        return np.asarray(coords, dtype=float) @ self.rotation + self.translation


# --------------------------------------------------------------------------
# PDB record surgery
# --------------------------------------------------------------------------


def atom_records_only(pdb_text: str, chain: str | None = None) -> str:
    """Keep only ATOM records, optionally restricted to one chain.

    This is exactly the input preparation DiffDock's published example performs,
    and it conveniently also removes HETATM records -- the AQ4 crystal ligand
    and the waters -- so the receptor we dock into is genuinely apo.
    """
    kept: list[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if chain and line[21:22].strip() != chain:
            continue
        kept.append(line.rstrip())
    kept.append("END")
    return "\n".join(kept) + "\n"


def extract_hetatm(pdb_text: str, resname: str, chain: str | None = None) -> str:
    """Pull one HETATM group (e.g. the AQ4 crystal ligand) into its own block."""
    target = resname.strip().upper()
    kept: list[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith("HETATM"):
            continue
        if line[17:20].strip().upper() != target:
            continue
        if chain and line[21:22].strip() != chain:
            continue
        kept.append(line.rstrip())
    if not kept:
        return ""
    kept.append("END")
    return "\n".join(kept) + "\n"


def truncate_to_residues(pdb_text: str, max_residues: int) -> str:
    """Keep only the first ``max_residues`` residues, by order of appearance.

    Used to shrink a receptor for diagnostics: hosted endpoints have request
    size limits, so a small receptor distinguishes "my request schema is wrong"
    from "my payload is too big".
    """
    kept: list[str] = []
    seen: list[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        # Residue identity is chain + sequence number + insertion code.
        key = line[21:27]
        if key not in seen:
            if len(seen) >= max_residues:
                break
            seen.append(key)
        kept.append(line.rstrip())
    kept.append("END")
    return "\n".join(kept) + "\n"


def mean_bfactor(pdb_text: str, ca_only: bool = True) -> float:
    """Mean B-factor. For ESMFold output this is mean per-residue confidence."""
    values = bfactors(pdb_text, ca_only=ca_only)
    return float(sum(values) / len(values)) if values else 0.0


def bfactors(pdb_text: str, ca_only: bool = True) -> list[float]:
    """B-factor column values (fixed-width columns 61-66 per the PDB spec)."""
    out: list[float] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        if ca_only and line[12:16].strip() != "CA":
            continue
        try:
            out.append(float(line[60:66]))
        except ValueError:
            continue
    return out


def sequence_from_fasta(fasta_text: str) -> str:
    """Concatenated sequence from the first record of a FASTA document."""
    lines = fasta_text.strip().splitlines()
    seq: list[str] = []
    seen_header = False
    for line in lines:
        if line.startswith(">"):
            if seen_header:
                break
            seen_header = True
            continue
        seq.append(line.strip())
    return "".join(seq)


# --------------------------------------------------------------------------
# Superposition
# --------------------------------------------------------------------------


def _parse(pdb_text: str, name: str = "s") -> Structure:
    return _PARSER.get_structure(name, io.StringIO(pdb_text))


def _ca_residues(pdb_text: str, chain: str | None = None):
    """Ordered (one-letter code, CA atom) pairs for standard amino acids."""
    structure = _parse(pdb_text)
    model = next(iter(structure), None)
    if model is None:
        return []
    out = []
    for ch in model:
        if chain and ch.id.strip() != chain:
            continue
        for residue in ch:
            if not is_aa(residue, standard=True):
                continue
            if "CA" not in residue:
                continue
            code = seq1(residue.get_resname().capitalize())
            if not code or code == "X":
                continue
            out.append((code, residue["CA"]))
    return out


def ca_superimpose(
    reference_pdb: str,
    mobile_pdb: str,
    reference_chain: str | None = None,
    mobile_chain: str | None = None,
) -> Superposition:
    """Superimpose ``mobile`` onto ``reference`` on sequence-aligned CA atoms.

    Residues are paired by aligning the two observed sequences, which is what
    makes this correct when the crystal structure has disordered gaps and uses
    author numbering while the predicted model is numbered from 1.
    """
    ref_pairs = _ca_residues(reference_pdb, reference_chain)
    mob_pairs = _ca_residues(mobile_pdb, mobile_chain)
    if not ref_pairs or not mob_pairs:
        raise ValueError("No standard-residue CA atoms found to superimpose.")

    ref_seq = "".join(code for code, _ in ref_pairs)
    mob_seq = "".join(code for code, _ in mob_pairs)

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    alignment = aligner.align(ref_seq, mob_seq)[0]

    fixed, moving = [], []
    for (ref_start, ref_end), (mob_start, mob_end) in zip(*alignment.aligned):
        for offset in range(ref_end - ref_start):
            fixed.append(ref_pairs[ref_start + offset][1])
            moving.append(mob_pairs[mob_start + offset][1])

    if len(fixed) < 3:
        raise ValueError(
            f"Only {len(fixed)} CA atoms could be paired; need at least 3."
        )

    superimposer = Superimposer()
    superimposer.set_atoms(fixed, moving)
    rotation, translation = superimposer.rotran
    return Superposition(
        rotation=np.asarray(rotation, dtype=float),
        translation=np.asarray(translation, dtype=float),
        rmsd=float(superimposer.rms),
        n_atoms=len(fixed),
    )


def transform_pdb(pdb_text: str, transform: Superposition) -> str:
    """Rewrite ATOM/HETATM coordinates through ``transform``."""
    out: list[str] = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            out.append(line.rstrip())
            continue
        try:
            xyz = np.array(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
        except ValueError:
            out.append(line.rstrip())
            continue
        x, y, z = transform.apply(xyz)
        out.append(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:].rstrip()}")
    return "\n".join(out) + "\n"


def transform_sdf(sdf_text: str, transform: Superposition) -> str:
    """Rewrite an SDF's conformer coordinates through ``transform``.

    Used to bring poses docked into the ESMFold model back into the crystal
    frame, so they can be compared with the 1M17 crystal ligand.
    """
    mol = Chem.MolFromMolBlock(sdf_text, sanitize=False, removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return sdf_text
    conformer = mol.GetConformer()
    coords = np.array(
        [list(conformer.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    )
    moved = transform.apply(coords)
    for index, (x, y, z) in enumerate(moved):
        conformer.SetAtomPosition(index, (float(x), float(y), float(z)))
    return Chem.MolToMolBlock(mol, kekulize=False)


# --------------------------------------------------------------------------
# Ligand geometry
# --------------------------------------------------------------------------


def smiles_to_sdf(smiles: str, random_seed: int = 0xF00D) -> str:
    """3D conformer for a SMILES: embed with ETKDG, then MMFF-minimise.

    This is the ligand input DiffDock expects when ``ligand_file_type="sdf"``.
    Falls back gracefully if MMFF is unavailable for the molecule.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Could not parse SMILES: {smiles!r}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        # Retry with random coordinates for awkward molecules.
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise ValueError(f"Could not embed a 3D conformer for {smiles!r}")

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=500)
    except Exception:  # pragma: no cover - optimisation is best-effort
        pass

    return Chem.MolToMolBlock(mol)


def ligand_from_pdb_block(pdb_block: str, template_smiles: str) -> Chem.Mol | None:
    """Build a proper molecule from HETATM records using a SMILES template.

    PDB files carry no bond orders, so the crystal ligand has to be reconciled
    against a reference molecule before it can be compared with a docked pose.
    """
    if not pdb_block.strip():
        return None
    mol = Chem.MolFromPDBBlock(pdb_block, sanitize=False, removeHs=True)
    if mol is None:
        return None
    # ``removeHs`` is ignored when sanitization is off, so strip explicitly:
    # the template has no explicit hydrogens, and a mismatched atom count would
    # make the later RMSD comparison fail silently.
    try:
        mol = Chem.RemoveAllHs(mol, sanitize=False)
    except Exception:
        pass
    template = Chem.MolFromSmiles(template_smiles)
    if template is None:
        return None
    try:
        return AllChem.AssignBondOrdersFromTemplate(template, mol)
    except Exception:
        return None


def pose_rmsd(
    pose_sdf: str,
    reference_mol: Chem.Mol,
) -> float | None:
    """Symmetry-aware, **in-place** RMSD between a docked pose and a reference.

    Uses ``CalcRMS``, not ``GetBestRMS``: the latter superimposes the two
    molecules first, which would report a small RMSD for a pose docked into
    entirely the wrong site. Returns ``None`` if the molecules cannot be
    matched.
    """
    probe = Chem.MolFromMolBlock(pose_sdf, sanitize=True, removeHs=True)
    if probe is None or reference_mol is None:
        return None
    try:
        value = rdMolAlign.CalcRMS(probe, reference_mol)
    except Exception:
        return None
    return None if math.isnan(value) else float(value)


def pose_rmsd_to_crystal(
    pose_sdf: str,
    crystal_pdb_block: str,
    template_smiles: str,
) -> float | None:
    """Convenience wrapper: crystal HETATM block + template SMILES -> RMSD."""
    reference = ligand_from_pdb_block(crystal_pdb_block, template_smiles)
    if reference is None:
        return None
    return pose_rmsd(pose_sdf, reference)


def pocket_center(pdb_block: str) -> tuple[float, float, float] | None:
    """Centroid of a coordinate block, used to zoom the complex viewer."""
    coords: list[tuple[float, float, float]] = []
    for line in pdb_block.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            coords.append(
                (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            )
        except ValueError:
            continue
    if not coords:
        return None
    array = np.array(coords)
    centroid = array.mean(axis=0)
    return (float(centroid[0]), float(centroid[1]), float(centroid[2]))


def sdf_centroid(sdf_text: str) -> tuple[float, float, float] | None:
    """Centroid of an SDF conformer, used to zoom the complex viewer."""
    mol = Chem.MolFromMolBlock(sdf_text, sanitize=False, removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    conformer = mol.GetConformer()
    coords = np.array(
        [list(conformer.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
    )
    centroid = coords.mean(axis=0)
    return (float(centroid[0]), float(centroid[1]), float(centroid[2]))
