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
from collections.abc import Sequence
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


def is_mmcif(text: str) -> bool:
    """Detect mmCIF by its own markers rather than trusting a file name.

    Boltz-2 returns mmCIF and OpenFold2 returns PDB records, but a cached run
    may hold either, so the format is sniffed where it is read.
    """
    head = text.lstrip()[:4096]
    return head.startswith("data_") or "_atom_site." in head


def atom_site_rows(text: str) -> tuple[list[str], list[list[str]]]:
    """Read an mmCIF ``_atom_site`` loop into its column names and rows.

    mmCIF is a tagged loop format: the header names its columns in order, and
    rows are whitespace-delimited. Reading it directly rather than through
    ``Bio.PDB.MMCIFParser`` is deliberate -- that parser requires columns such
    as ``label_alt_id`` that a minimally-written file may omit, and we do not
    control what the folding service emits.
    """
    columns: list[str] = []
    rows: list[list[str]] = []
    state = "scan"
    for raw in text.splitlines():
        line = raw.strip()
        if state == "scan":
            if line.startswith("_atom_site."):
                columns = [line.split(".", 1)[1].split()[0]]
                state = "header"
            continue
        if state == "header":
            if line.startswith("_atom_site."):
                columns.append(line.split(".", 1)[1].split()[0])
                continue
            state = "rows"
        if state == "rows":
            if not line or line[0] in "#_" or line.startswith(("loop_", "data_")):
                break
            fields = line.split()
            if len(fields) == len(columns):
                rows.append(fields)
    return columns, rows


def to_pdb(text: str) -> str:
    """Convert mmCIF to PDB ATOM/HETATM records; pass PDB text through.

    This exists for exactly one reason: DiffDock's ``protein`` field takes PDB
    text and has no mmCIF option. mmCIF is the richer format and remains the
    canonical stored artifact -- 3Dmol.js renders it directly -- so the
    conversion happens only at the docking boundary, where it is forced on us.

    PDB's fixed-width records cannot express more than 99,999 atoms, 9,999
    residues per chain, or multi-character chain ids. A structure beyond those
    limits raises rather than silently writing corrupt columns.
    """
    if not is_mmcif(text):
        return text

    columns, rows = atom_site_rows(text)
    if not rows:
        raise ValueError("mmCIF has no readable _atom_site rows to convert.")

    def column(*names: str) -> int:
        for name in names:
            if name in columns:
                return columns.index(name)
        return -1

    i_group = column("group_PDB")
    i_serial = column("id")
    i_name = column("label_atom_id", "auth_atom_id")
    i_alt = column("label_alt_id")
    i_res = column("label_comp_id", "auth_comp_id")
    i_chain = column("auth_asym_id", "label_asym_id")
    i_seq = column("auth_seq_id", "label_seq_id")
    i_x, i_y, i_z = column("Cartn_x"), column("Cartn_y"), column("Cartn_z")
    i_occ = column("occupancy")
    i_b = column("B_iso_or_equiv")
    i_elem = column("type_symbol")

    if min(i_name, i_res, i_chain, i_seq, i_x, i_y, i_z) < 0:
        raise ValueError(
            "mmCIF _atom_site loop is missing columns required to write PDB "
            f"records. Found: {sorted(columns)}"
        )

    def field(row: list[str], index: int, default: str = "") -> str:
        if index < 0:
            return default
        value = row[index].strip().strip("\"'")
        return default if value in (".", "?") else value

    lines: list[str] = []
    for position, row in enumerate(rows, start=1):
        record = field(row, i_group, "ATOM").upper()
        if record not in ("ATOM", "HETATM"):
            record = "ATOM"
        try:
            serial = int(field(row, i_serial, str(position)))
        except ValueError:
            serial = position
        name = field(row, i_name)
        altloc = field(row, i_alt)[:1]
        resname = field(row, i_res)[:3]
        chain = field(row, i_chain, "A")
        element = field(row, i_elem)

        if len(chain) > 1:
            raise ValueError(
                f"Chain id {chain!r} needs more than one character, which PDB "
                f"records cannot express. Dock this structure as mmCIF-native "
                f"or rename the chains."
            )
        try:
            resseq = int(field(row, i_seq, "0"))
        except ValueError:
            resseq = 0
        if not -999 <= resseq <= 9999 or serial > 99_999:
            raise ValueError(
                "Structure exceeds PDB's fixed-width limits (99,999 atoms / "
                "9,999 residues), so it cannot be converted for docking."
            )
        try:
            x, y, z = (float(row[i_x]), float(row[i_y]), float(row[i_z]))
        except (ValueError, IndexError):
            continue
        try:
            occupancy = float(field(row, i_occ, "1.00"))
        except ValueError:
            occupancy = 1.0
        try:
            bfactor = float(field(row, i_b, "0.00"))
        except ValueError:
            bfactor = 0.0

        # PDB atom names are element-aligned: a one-letter element starts in
        # column 14, so " CA " not "CA  ". Four-character names fill the field.
        atom_name = name if len(name) >= 4 else f" {name:<3}"

        lines.append(
            f"{record:<6}{serial:>5} {atom_name:<4}{altloc:1}{resname:>3}"
            f" {chain:1}{resseq:>4}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{bfactor:6.2f}"
            f"          {element:>2}"
        )

    lines.append("END")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# PDB record surgery
# --------------------------------------------------------------------------


def atom_records_only(pdb_text: str, chain: str | None = None) -> str:
    """Keep only ATOM records, optionally restricted to one chain.

    This is exactly the input preparation DiffDock's published example performs,
    and it conveniently also removes HETATM records -- the AQ4 crystal ligand
    and the waters -- so the receptor we dock into is genuinely apo.
    """
    pdb_text = to_pdb(pdb_text)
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
    pdb_text = to_pdb(pdb_text)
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
    pdb_text = to_pdb(pdb_text)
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


def coords_from_block(block: str) -> np.ndarray:
    """ATOM/HETATM coordinates from a PDB block, as an (N, 3) array."""
    block = to_pdb(block)
    rows: list[list[float]] = []
    for line in block.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            rows.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )
        except ValueError:
            continue
    return np.array(rows, dtype=float) if rows else np.empty((0, 3))


def extract_pocket(
    pdb_text: str,
    reference_coords: np.ndarray,
    radius: float = 18.0,
    chain: str | None = None,
) -> str:
    """ATOM records for whole residues within ``radius`` of a reference ligand.

    Hosted DiffDock takes the receptor inline, and the full EGFR kinase domain
    is a ~201 KiB request, which the service rejects. Cropping to the binding
    site fixes that and is the better input anyway: DiffDock only needs the
    pocket and its surroundings, not the entire domain.

    Residues are kept whole -- a residue with any atom in range contributes all
    of its atoms -- so the receptor stays chemically sensible rather than having
    side chains sliced off.
    """
    pdb_text = to_pdb(pdb_text)
    reference = np.asarray(reference_coords, dtype=float)
    if reference.size == 0:
        raise ValueError("No reference coordinates supplied for the pocket crop.")

    by_residue: dict[str, list[str]] = {}
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if chain and line[21:22].strip() != chain:
            continue
        by_residue.setdefault(line[21:27], []).append(line.rstrip())

    kept: list[str] = []
    for lines in by_residue.values():
        xyz = coords_from_block("\n".join(lines))
        if xyz.size == 0:
            continue
        # Closest approach between this residue and any reference atom.
        nearest = np.linalg.norm(
            xyz[:, None, :] - reference[None, :, :], axis=2
        ).min()
        if nearest <= radius:
            kept.extend(lines)

    if not kept:
        raise ValueError(
            f"No residues found within {radius} A of the reference coordinates."
        )
    kept.append("END")
    return "\n".join(kept) + "\n"


@dataclass(frozen=True)
class PocketCrop:
    """A receptor cropped to fit a request budget."""

    pdb: str
    radius: float
    n_residues: int
    request_bytes: int
    cropped: bool


def fit_receptor_to_budget(
    pdb_text: str,
    reference_coords: np.ndarray,
    overhead_bytes: int = 0,
    max_bytes: int = 150_000,
    radii: Sequence[float] = (22.0, 20.0, 18.0, 16.0, 14.0, 12.0, 10.0),
    chain: str | None = None,
) -> PocketCrop:
    """Crop a receptor to the largest radius that fits inside ``max_bytes``.

    Tries the full receptor first, then progressively tighter pockets, so a
    small target is sent whole and a large one is cropped only as much as the
    budget demands. ``overhead_bytes`` accounts for the rest of the request
    body (the ligand and parameters).
    """
    full = atom_records_only(pdb_text, chain)
    if len(full) + overhead_bytes <= max_bytes:
        return PocketCrop(
            pdb=full,
            radius=float("inf"),
            n_residues=len({l[21:27] for l in full.splitlines() if l.startswith("ATOM")}),
            request_bytes=len(full) + overhead_bytes,
            cropped=False,
        )

    last_error: Exception | None = None
    for radius in radii:
        try:
            cropped = extract_pocket(pdb_text, reference_coords, radius, chain)
        except ValueError as exc:
            last_error = exc
            continue
        size = len(cropped) + overhead_bytes
        if size <= max_bytes:
            return PocketCrop(
                pdb=cropped,
                radius=radius,
                n_residues=len(
                    {l[21:27] for l in cropped.splitlines() if l.startswith("ATOM")}
                ),
                request_bytes=size,
                cropped=True,
            )

    raise ValueError(
        f"Could not crop the receptor under {max_bytes} bytes even at "
        f"{min(radii)} A."
        + (f" Last error: {last_error}" if last_error else "")
    )


def mean_bfactor(pdb_text: str, ca_only: bool = True) -> float:
    """Mean B-factor. For ESMFold output this is mean per-residue confidence."""
    pdb_text = to_pdb(pdb_text)
    values = bfactors(pdb_text, ca_only=ca_only)
    return float(sum(values) / len(values)) if values else 0.0


def bfactors(pdb_text: str, ca_only: bool = True) -> list[float]:
    """B-factor column values (fixed-width columns 61-66 per the PDB spec)."""
    pdb_text = to_pdb(pdb_text)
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
# Superposition
# --------------------------------------------------------------------------


def _parse(pdb_text: str, name: str = "s") -> Structure:
    """Parse either format. mmCIF is detected from the text, not declared."""
    # One code path: mmCIF is converted to PDB records first, so there is a
    # single parser to reason about and no dependency on Bio's stricter mmCIF
    # column requirements.
    return _PARSER.get_structure(name, io.StringIO(to_pdb(pdb_text)))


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
    pdb_text = to_pdb(pdb_text)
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
