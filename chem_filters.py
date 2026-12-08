"""RDKit descriptor calculation, deduplication and drug-likeness filtering.

Pure, offline and stateless: no network, no file IO, no global state. The
functions here are the ones the Filter tab renders directly, so they return the
per-rule pass/fail booleans rather than just a violation count.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, QED, rdFingerprintGenerator
from rdkit.DataStructs import TanimotoSimilarity

# RDKit is noisy about unparseable SMILES; we report validity ourselves.
RDLogger.DisableLog("rdApp.*")

#: Lipinski's rule of five. Each entry is (column, limit, human label).
LIPINSKI_RULES: tuple[tuple[str, float, str], ...] = (
    ("mw", 500.0, "MW <= 500"),
    ("logp", 5.0, "LogP <= 5"),
    ("hbd", 5.0, "HBD <= 5"),
    ("hba", 10.0, "HBA <= 10"),
)

#: Column names for the per-rule pass booleans, in rule order.
PASS_COLUMNS = tuple(f"pass_{name}" for name, _, _ in LIPINSKI_RULES)

DESCRIPTOR_COLUMNS = ("mw", "logp", "hbd", "hba", "tpsa", "qed")

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


@dataclass(frozen=True)
class FunnelCounts:
    """Counts for the Filter tab's funnel chart.

    ``unique`` counts distinct *raw* SMILES strings as returned by MolMIM;
    ``valid`` counts molecules that RDKit could parse, after collapsing
    duplicates by canonical SMILES (two different raw strings can describe the
    same molecule). ``drug_like`` counts those within the violation budget.
    """

    generated: int
    unique: int
    valid: int
    drug_like: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    @property
    def stages(self) -> list[tuple[str, int]]:
        return [
            ("Generated", self.generated),
            ("Unique", self.unique),
            ("Valid", self.valid),
            ("Drug-like", self.drug_like),
        ]


def canonical_smiles(smiles: str) -> str | None:
    """Canonical SMILES, or ``None`` if RDKit cannot parse the input."""
    if not smiles or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


def to_mol(smiles: str) -> Chem.Mol | None:
    """Parse SMILES to an RDKit mol, or ``None``."""
    if not smiles or not smiles.strip():
        return None
    return Chem.MolFromSmiles(smiles.strip())


def describe(smiles: str) -> dict[str, object] | None:
    """Compute descriptors, per-rule passes and violation count for one SMILES.

    Returns ``None`` for unparseable input so callers can count validity.
    """
    mol = to_mol(smiles)
    if mol is None:
        return None

    row: dict[str, object] = {
        "canonical_smiles": Chem.MolToSmiles(mol),
        "mw": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
        "tpsa": float(Descriptors.TPSA(mol)),
        "qed": float(QED.qed(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
    }

    violations = 0
    for (column, limit, _label), pass_column in zip(LIPINSKI_RULES, PASS_COLUMNS):
        passed = float(row[column]) <= limit  # type: ignore[arg-type]
        row[pass_column] = bool(passed)
        if not passed:
            violations += 1
    row["lipinski_violations"] = violations
    return row


def lipinski_violations(smiles: str) -> int | None:
    """Number of rule-of-five violations, or ``None`` if unparseable."""
    row = describe(smiles)
    return None if row is None else int(row["lipinski_violations"])  # type: ignore[arg-type]


def fingerprint(mol: Chem.Mol):
    """Morgan (ECFP4-like) bit vector, via the current generator API."""
    return _MORGAN.GetFingerprint(mol)


def tanimoto(smiles_a: str, smiles_b: str) -> float | None:
    """Tanimoto similarity between two SMILES, or ``None`` if either fails."""
    mol_a, mol_b = to_mol(smiles_a), to_mol(smiles_b)
    if mol_a is None or mol_b is None:
        return None
    return float(TanimotoSimilarity(fingerprint(mol_a), fingerprint(mol_b)))


def dedupe_by_canonical(smiles_list: Iterable[str]) -> list[str]:
    """Canonical SMILES, order-preserving, duplicates and invalids removed."""
    seen: set[str] = set()
    out: list[str] = []
    for smiles in smiles_list:
        canonical = canonical_smiles(smiles)
        if canonical is None or canonical in seen:
            continue
        seen.add(canonical)
        out.append(canonical)
    return out


def profile_molecules(
    records: Sequence[Mapping[str, object]],
    seeds: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, FunnelCounts]:
    """Build the descriptor table for generated molecules.

    ``records`` is one dict per generated molecule with at least ``smiles``, and
    optionally ``score``, ``seed_name`` and ``seed_smiles``. Duplicates are
    collapsed by canonical SMILES, keeping the first occurrence (and therefore
    its seed attribution and score).

    Returns the table plus :class:`FunnelCounts` so the funnel chart never has
    to recompute -- and cannot disagree with the table.
    """
    seeds = dict(seeds or {})
    generated_total = len(records)
    unique_raw = len({str(r.get("smiles", "")).strip() for r in records if r.get("smiles")})

    rows: list[dict[str, object]] = []
    seen_canonical: set[str] = set()

    for record in records:
        raw_smiles = str(record.get("smiles", "") or "")
        described = describe(raw_smiles)
        if described is None:
            continue
        canonical = str(described["canonical_smiles"])
        if canonical in seen_canonical:
            continue
        seen_canonical.add(canonical)

        seed_name = record.get("seed_name")
        seed_smiles = record.get("seed_smiles") or (
            seeds.get(str(seed_name)) if seed_name else None
        )
        similarity = (
            tanimoto(canonical, str(seed_smiles)) if seed_smiles else None
        )
        canonical_seed = canonical_smiles(str(seed_smiles)) if seed_smiles else None

        rows.append(
            {
                "smiles": canonical,
                "raw_smiles": raw_smiles,
                "seed_name": seed_name,
                "seed_smiles": seed_smiles,
                "molmim_score": record.get("score"),
                "similarity_to_seed": similarity,
                "is_seed": bool(canonical_seed and canonical == canonical_seed),
                **{k: v for k, v in described.items() if k != "canonical_smiles"},
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(
            columns=[
                "smiles", "raw_smiles", "seed_name", "seed_smiles", "molmim_score",
                "similarity_to_seed", "is_seed", *DESCRIPTOR_COLUMNS,
                "heavy_atoms", "rotatable_bonds", *PASS_COLUMNS,
                "lipinski_violations",
            ]
        )

    counts = FunnelCounts(
        generated=generated_total,
        unique=unique_raw,
        valid=len(df),
        drug_like=0,
    )
    return df, counts


def apply_druglike_filter(
    df: pd.DataFrame,
    max_violations: int = 1,
    counts: FunnelCounts | None = None,
) -> tuple[pd.DataFrame, FunnelCounts]:
    """Keep molecules within the violation budget, sorted by QED descending."""
    if df.empty:
        kept = df.copy()
    else:
        kept = df[df["lipinski_violations"] <= max_violations].copy()
        kept = kept.sort_values("qed", ascending=False, ignore_index=True)

    if counts is None:
        counts = FunnelCounts(
            generated=len(df), unique=len(df), valid=len(df), drug_like=len(kept)
        )
    else:
        counts = FunnelCounts(
            generated=counts.generated,
            unique=counts.unique,
            valid=counts.valid,
            drug_like=len(kept),
        )
    return kept, counts


def select_for_docking(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    """Top ``top_n`` molecules by QED, keeping the seeds if present.

    Seeds are retained because the erlotinib pose is what we can score against
    the 1M17 crystal ligand -- losing it would cost the demo its validation.
    """
    if df.empty:
        return df.copy()

    ranked = df.sort_values("qed", ascending=False, ignore_index=True)
    seeds = ranked[ranked["is_seed"]] if "is_seed" in ranked.columns else ranked.iloc[:0]
    others = ranked[~ranked.index.isin(seeds.index)]

    selected = pd.concat([seeds, others], ignore_index=True).head(max(top_n, 0))
    return selected.reset_index(drop=True)
