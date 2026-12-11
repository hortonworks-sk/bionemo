"""Pipeline stages, caching and orchestration.

The five ``stage_*`` functions are stateless: they take explicit inputs, return
values, and never read or write the cache. That is what makes them directly
reusable as LLM tools later. Persistence is :class:`RunStore`'s job, and
:func:`run_pipeline` is the only thing that knows about both.

The cache exists so a live demo never depends on a fresh API call: every tab in
the app renders from ``results/`` alone.
"""

from __future__ import annotations

import json
import logging
import platform
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

import pandas as pd
import requests

import bionemo_client as client
import chem_filters as cf
import config as cfg
import structure_utils as su
from config import Settings

logger = logging.getLogger(__name__)

ProgressFn = Callable[[str, float, str], None]


def _noop_progress(stage: str, fraction: float, message: str) -> None:
    logger.info("[%s] %.0f%% %s", stage, fraction * 100, message)


# --------------------------------------------------------------------------
# Public data acquisition (RCSB)
# --------------------------------------------------------------------------


def fetch_target_sequence(pdb_id: str = cfg.TARGET_PDB_ID, timeout: float = 30.0) -> str:
    """Download the FASTA sequence for a PDB entry from RCSB."""
    url = cfg.RCSB_FASTA_URL.format(pdb_id=pdb_id)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    sequence = su.sequence_from_fasta(response.text)
    if not sequence:
        raise RuntimeError(f"No sequence found in RCSB FASTA for {pdb_id}.")
    return sequence


def fetch_target_pdb(pdb_id: str = cfg.TARGET_PDB_ID, timeout: float = 60.0) -> str:
    """Download the experimental structure for a PDB entry from RCSB."""
    url = cfg.RCSB_PDB_URL.format(pdb_id=pdb_id)
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    if "ATOM" not in response.text:
        raise RuntimeError(f"RCSB response for {pdb_id} contains no ATOM records.")
    return response.text


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


@dataclass
class CachedRun:
    """Everything the app needs, loaded from disk."""

    meta: dict[str, object] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    experimental_pdb: str | None = None
    esmfold_pdb: str | None = None
    crystal_ligand_pdb: str | None = None
    #: The receptor blocks actually sent to DiffDock, keyed by receptor name.
    #: Rendering these rather than rebuilding them keeps the Dock tab honest:
    #: what you see is what was docked into, pocket crop and all.
    receptor_pdbs: dict[str, str] = field(default_factory=dict)
    generated: pd.DataFrame | None = None
    filtered: pd.DataFrame | None = None
    hits: pd.DataFrame | None = None

    @property
    def exists(self) -> bool:
        return bool(self.meta) or self.esmfold_pdb is not None

    @property
    def timestamp(self) -> str | None:
        value = self.meta.get("timestamp")
        return str(value) if value else None

    @property
    def mode(self) -> str:
        return str(self.meta.get("mode", "cached"))

    @property
    def funnel_counts(self) -> list[tuple[str, int]]:
        raw = self.meta.get("funnel") or {}
        if not isinstance(raw, Mapping) or not raw:
            return []
        return [
            ("Generated", int(raw.get("generated", 0))),
            ("Unique", int(raw.get("unique", 0))),
            ("Valid", int(raw.get("valid", 0))),
            ("Drug-like", int(raw.get("drug_like", 0))),
        ]

    def stage_done(self, stage: str) -> bool:
        return stage in self.timings

    @property
    def total_time(self) -> float:
        return float(self.timings.get("total", sum(
            v for k, v in self.timings.items() if k != "total"
        )))


class RunStore:
    """Owns the ``results/`` directory and the artifacts inside it."""

    TARGET_PDB = "target.pdb"
    #: The predicted structure, stored in whatever format the model returned.
    #: Boltz-2 emits mmCIF, OpenFold2/ESMFold emit PDB records; both are read
    #: back by sniffing the content, so a cached run from either works.
    ESMFOLD_PDB = "esmfold.pdb"
    PREDICTED_CIF = "predicted.cif"
    CRYSTAL_LIGAND_PDB = "crystal_ligand.pdb"
    #: The receptor block actually sent to DiffDock, per receptor name. Stored
    #: so the Dock tab renders exactly what was docked into rather than
    #: reconstructing it and risking a mismatch.
    RECEPTOR_PDB = "receptor_{name}.pdb"
    GENERATED = "generated.parquet"
    FILTERED = "filtered.parquet"
    HITS = "hits.parquet"
    TIMINGS = "timings.json"
    META = "run_meta.json"
    RAW_DIR = "raw"

    def __init__(self, directory: Path | str) -> None:
        self.dir = Path(directory)

    def path(self, name: str) -> Path:
        return self.dir / name

    def ensure(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- writers ---------------------------------------------------------
    def write_text(self, name: str, text: str) -> Path:
        self.ensure()
        target = self.path(name)
        target.write_text(text, encoding="utf-8")
        return target

    def write_frame(self, name: str, df: pd.DataFrame) -> Path:
        self.ensure()
        target = self.path(name)
        df.to_parquet(target, index=False)
        return target

    def write_json(self, name: str, payload: Mapping[str, object]) -> Path:
        self.ensure()
        target = self.path(name)
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return target

    def write_raw_response(self, name: str, payload: object) -> Path:
        """Keep a raw API response for schema diagnosis."""
        raw_dir = self.dir / self.RAW_DIR
        raw_dir.mkdir(parents=True, exist_ok=True)
        target = raw_dir / f"{name}.json"
        target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return target

    # -- readers ---------------------------------------------------------
    def read_text(self, name: str) -> str | None:
        target = self.path(name)
        if not target.exists():
            return None
        return target.read_text(encoding="utf-8")

    def read_frame(self, name: str) -> pd.DataFrame | None:
        target = self.path(name)
        if not target.exists():
            return None
        try:
            return pd.read_parquet(target)
        except Exception as exc:  # pragma: no cover - corrupt cache
            logger.warning("Could not read %s: %s", target, exc)
            return None

    def read_json(self, name: str) -> dict[str, object]:
        target = self.path(name)
        if not target.exists():
            return {}
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:  # pragma: no cover - corrupt cache
            logger.warning("Could not parse %s: %s", target, exc)
            return {}
        return data if isinstance(data, dict) else {}

    def read_receptors(self) -> dict[str, str]:
        """Every persisted receptor block, keyed by receptor name."""
        found: dict[str, str] = {}
        prefix, suffix = self.RECEPTOR_PDB.split("{name}")
        if not self.dir.exists():
            return found
        for path in sorted(self.dir.glob(f"{prefix}*{suffix}")):
            name = path.name[len(prefix) : len(path.name) - len(suffix)]
            if name:
                found[name] = path.read_text(encoding="utf-8")
        return found

    def load(self) -> CachedRun:
        return CachedRun(
            meta=self.read_json(self.META),
            timings={
                k: float(v)
                for k, v in self.read_json(self.TIMINGS).items()
                if isinstance(v, (int, float))
            },
            experimental_pdb=self.read_text(self.TARGET_PDB),
            esmfold_pdb=(
                self.read_text(self.PREDICTED_CIF)
                or self.read_text(self.ESMFOLD_PDB)
            ),
            crystal_ligand_pdb=self.read_text(self.CRYSTAL_LIGAND_PDB),
            receptor_pdbs=self.read_receptors(),
            generated=self.read_frame(self.GENERATED),
            filtered=self.read_frame(self.FILTERED),
            hits=self.read_frame(self.HITS),
        )


# --------------------------------------------------------------------------
# Stage 1-5: stateless functions
# --------------------------------------------------------------------------


def stage_fold(
    sequence: str,
    settings: Settings,
    session: requests.Session | None = None,
) -> client.FoldResult:
    """Sequence -> predicted structure, via hosted ESMFold."""
    return client.fold(sequence, settings, session=session)


def stage_generate(
    seeds: Mapping[str, str],
    settings: Settings,
    session: requests.Session | None = None,
    progress: ProgressFn = _noop_progress,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Seed SMILES -> generated analogs, via hosted MolMIM.

    The seeds themselves are included in the output so they flow through
    filtering and docking; the erlotinib pose is what we can validate against
    the 1M17 crystal ligand.
    """
    records: list[dict[str, object]] = []
    raw_keys: dict[str, object] = {}
    errors: dict[str, str] = {}

    total = max(len(seeds), 1)
    for index, (name, smiles) in enumerate(seeds.items()):
        progress("Generate", index / total, f"MolMIM: {name}")
        # Carry the seed through as its own record.
        records.append(
            {"smiles": smiles, "seed_name": name, "seed_smiles": smiles,
             "score": None, "source": "seed"}
        )
        try:
            result = client.generate_molecules(smiles, settings, session=session)
        except client.BioNeMoError as exc:
            logger.error("MolMIM failed for %s: %s", name, exc)
            errors[name] = str(exc)
            continue

        raw_keys[name] = {**result.raw_keys, "score_type": result.score_type}
        for molecule in result.molecules:
            records.append(
                {
                    "smiles": molecule.smiles,
                    "seed_name": name,
                    "seed_smiles": smiles,
                    "score": molecule.score,
                    "source": "molmim",
                }
            )

    if errors:
        raw_keys["errors"] = errors
    progress("Generate", 1.0, f"{len(records)} molecules")
    return records, raw_keys


def stage_filter(
    records: Sequence[Mapping[str, object]],
    seeds: Mapping[str, str],
    settings: Settings,
) -> tuple[pd.DataFrame, pd.DataFrame, cf.FunnelCounts]:
    """Generated molecules -> descriptor table and the drug-like subset."""
    profiled, counts = cf.profile_molecules(records, seeds)
    kept, counts = cf.apply_druglike_filter(
        profiled, settings.max_lipinski_violations, counts
    )
    return profiled, kept, counts


def stage_dock(
    receptors: Mapping[str, str],
    ligands: pd.DataFrame,
    settings: Settings,
    crystal_ligand_block: str | None = None,
    frame_transforms: Mapping[str, su.Superposition] | None = None,
    session: requests.Session | None = None,
    progress: ProgressFn = _noop_progress,
    store: RunStore | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Dock each ligand into each receptor, keeping every pose.

    ``frame_transforms`` maps a receptor name to the transform that brings its
    coordinates into the experimental frame. Poses from a receptor with a
    transform are moved into that frame before their RMSD to the crystal ligand
    is measured, so the two receptors' numbers are comparable.
    """
    rows: list[dict[str, object]] = []
    raw_keys: dict[str, object] = {}
    errors: list[dict[str, str]] = []
    transforms = dict(frame_transforms or {})

    crystal_reference = None
    if crystal_ligand_block:
        crystal_reference = su.ligand_from_pdb_block(
            crystal_ligand_block, cfg.SEED_SMILES[cfg.CRYSTAL_LIGAND_SEED]
        )

    jobs = [
        (receptor_name, receptor_pdb, row)
        for receptor_name, receptor_pdb in receptors.items()
        for _, row in ligands.iterrows()
    ]
    total = max(len(jobs), 1)

    for index, (receptor_name, receptor_pdb, row) in enumerate(jobs):
        smiles = str(row["smiles"])
        label = str(row.get("seed_name") or "analog")
        progress(
            "Dock",
            index / total,
            f"DiffDock {index + 1}/{total}: {label} into {receptor_name}",
        )

        try:
            ligand_sdf = su.smiles_to_sdf(smiles)
        except ValueError as exc:
            logger.warning("Could not build a 3D conformer for %s: %s", smiles, exc)
            errors.append({"smiles": smiles, "receptor": receptor_name, "error": str(exc)})
            continue

        try:
            result = client.dock(receptor_pdb, ligand_sdf, settings, session=session)
        except client.BioNeMoError as exc:
            logger.error("DiffDock failed for %s into %s: %s", smiles, receptor_name, exc)
            errors.append({"smiles": smiles, "receptor": receptor_name, "error": str(exc)})
            continue

        raw_keys.setdefault(receptor_name, result.raw_keys)

        transform = transforms.get(receptor_name)
        poses = list(result.poses)
        if transform is not None:
            poses = [su.transform_sdf(pose, transform) for pose in poses]

        rmsd = None
        if crystal_reference is not None and bool(row.get("is_seed")) and (
            label == cfg.CRYSTAL_LIGAND_SEED
        ):
            best = (
                poses[
                    max(
                        range(len(result.confidences)),
                        key=result.confidences.__getitem__,
                    )
                ]
                if result.confidences and poses
                else (poses[0] if poses else None)
            )
            if best:
                rmsd = su.pose_rmsd(best, crystal_reference)

        rows.append(
            {
                "smiles": smiles,
                "seed_name": row.get("seed_name"),
                "is_seed": bool(row.get("is_seed")),
                "receptor": receptor_name,
                "qed": float(row["qed"]) if "qed" in row else None,
                "mw": float(row["mw"]) if "mw" in row else None,
                "logp": float(row["logp"]) if "logp" in row else None,
                "lipinski_violations": (
                    int(row["lipinski_violations"])
                    if "lipinski_violations" in row
                    else None
                ),
                "similarity_to_seed": row.get("similarity_to_seed"),
                "best_confidence": result.best_confidence,
                "all_confidences": [float(c) for c in result.confidences],
                "pose_sdfs": poses,
                "n_poses": len(poses),
                "rmsd_to_crystal": rmsd,
                "dock_elapsed_s": result.elapsed_s,
                "dock_status": result.status,
            }
        )

    if errors:
        raw_keys["errors"] = errors
    progress("Dock", 1.0, f"{len(rows)} docked results")
    return rows, raw_keys


def stage_rank(dock_rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    """Rank docked results by DiffDock confidence, descending.

    Confidence is DiffDock's own pose-quality score. It is **not** a binding
    affinity and must not be presented as one.
    """
    if not dock_rows:
        return pd.DataFrame(
            columns=[
                "rank", "smiles", "seed_name", "is_seed", "receptor", "qed", "mw",
                "logp", "lipinski_violations", "similarity_to_seed",
                "best_confidence", "all_confidences", "pose_sdfs", "n_poses",
                "rmsd_to_crystal", "dock_elapsed_s", "dock_status",
            ]
        )

    df = pd.DataFrame(list(dock_rows))
    df = df.sort_values(
        "best_confidence", ascending=False, na_position="last", ignore_index=True
    )
    df.insert(0, "rank", range(1, len(df) + 1))
    return df


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def _versions() -> dict[str, str]:
    import rdkit
    import Bio

    return {
        "python": platform.python_version(),
        "rdkit": rdkit.__version__,
        "biopython": Bio.__version__,
        "pandas": pd.__version__,
    }


@dataclass
class RunReport:
    """Summary of a live run, for the CLI and the app."""

    timings: dict[str, float]
    meta: dict[str, object]
    hits: pd.DataFrame
    filtered: pd.DataFrame
    generated: pd.DataFrame
    errors: list[str] = field(default_factory=list)


def fetch_target_only(settings: Settings) -> CachedRun:
    """Populate ``results/`` with the target structure alone -- no API key.

    The target comes from RCSB, not from NVIDIA, so the Fold tab can show a real
    protein before any hosted endpoint has been called. That matters for a demo:
    an empty app is not a demo, and the folding backend being down is not a
    reason to have nothing on screen.
    """
    store = RunStore(settings.results_dir)
    store.ensure()
    sequence = fetch_target_sequence(cfg.TARGET_PDB_ID)
    experimental_pdb = fetch_target_pdb(cfg.TARGET_PDB_ID)

    store.write_text(RunStore.TARGET_PDB, experimental_pdb)
    crystal_ligand = su.extract_hetatm(
        experimental_pdb, cfg.CRYSTAL_LIGAND_RESNAME, cfg.TARGET_CHAIN
    )
    if crystal_ligand.strip():
        store.write_text(RunStore.CRYSTAL_LIGAND_PDB, crystal_ligand)

    store.write_json(
        RunStore.META,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "mode": "live",
            "params": settings.public_params(),
            "sequence_length": len(sequence),
            "mean_confidence": None,
            "fold_available": False,
            "receptors": {},
            "observed_response_schemas": {},
            "versions": _versions(),
            "errors": [
                "Target-only run: the experimental "
                f"{cfg.TARGET_PDB_ID} structure was fetched from RCSB and no "
                "hosted endpoint was called. Run with --generate --dock for the "
                "full pipeline."
            ],
            "stages_run": {
                "fold": False, "generate": False, "filter": False, "dock": False,
            },
        },
    )
    store.write_json(RunStore.TIMINGS, {})
    return store.load()


def run_pipeline(
    settings: Settings,
    *,
    do_generate: bool = True,
    do_dock: bool = True,
    progress: ProgressFn = _noop_progress,
    store: RunStore | None = None,
) -> RunReport:
    """Run the pipeline end to end and persist every artifact.

    ``do_generate=False`` reuses the cached generated molecules, and
    ``do_dock=False`` stops after filtering. Both exist so a CAI Job can run the
    expensive half separately from the cheap half.
    """
    store = store or RunStore(settings.results_dir)
    store.ensure()
    settings.require_api_key()

    timings: dict[str, float] = {}
    raw_keys: dict[str, object] = {}
    errors: list[str] = []
    receptor_meta: dict[str, dict[str, object]] = {}
    started = time.monotonic()
    session = requests.Session()

    try:
        # -- public data ------------------------------------------------
        progress("Fold", 0.0, "Fetching target data from RCSB")
        t0 = time.monotonic()
        sequence = fetch_target_sequence(cfg.TARGET_PDB_ID)
        experimental_pdb = fetch_target_pdb(cfg.TARGET_PDB_ID)
        store.write_text(RunStore.TARGET_PDB, experimental_pdb)

        crystal_ligand = su.extract_hetatm(
            experimental_pdb, cfg.CRYSTAL_LIGAND_RESNAME, cfg.TARGET_CHAIN
        )
        if crystal_ligand:
            store.write_text(RunStore.CRYSTAL_LIGAND_PDB, crystal_ligand)
        else:
            errors.append(
                f"No {cfg.CRYSTAL_LIGAND_RESNAME} HETATM records found in "
                f"{cfg.TARGET_PDB_ID}; pose-vs-crystal RMSD will be unavailable."
            )
        timings["Fetch"] = time.monotonic() - t0

        # -- stage 1: fold ----------------------------------------------
        # Folding is not allowed to sink the run. If ESMFold is unreachable or
        # the account is not entitled to it, stages 2-5 are still perfectly
        # demonstrable against the experimental structure, so record the failure
        # and carry on with a degraded run rather than losing everything.
        progress(
            "Fold", 0.2,
            f"{settings.fold_backend}: {len(sequence)} residues "
            f"(connection held open, up to {settings.http_timeout:.0f}s)",
        )
        fold_result: client.FoldResult | None = None
        try:
            fold_result = stage_fold(sequence, settings, session=session)
        except (client.BioNeMoError, ValueError) as exc:
            errors.append(
                f"{settings.fold_backend} returned no structure for this run "
                f"({exc}). The Fold tab falls back to the experimental "
                f"{cfg.TARGET_PDB_ID} structure and docking uses the "
                f"experimental receptor only."
            )
            raw_keys["esmfold"] = {
                "backend": settings.fold_backend, "error": str(exc)
            }
            progress("Fold", 1.0, f"{settings.fold_backend} unavailable; continuing")
        else:
            fold_artifact = (
                RunStore.PREDICTED_CIF
                if fold_result.structure_format in ("mmcif", "cif")
                else RunStore.ESMFOLD_PDB
            )
            store.write_text(fold_artifact, fold_result.pdb)
            timings["Fold"] = fold_result.elapsed_s
            raw_keys["esmfold"] = fold_result.raw_keys
            progress(
                "Fold", 1.0,
                f"mean confidence {fold_result.mean_confidence:.1f}",
            )

        # -- stage 2: generate ------------------------------------------
        if do_generate:
            t0 = time.monotonic()
            records, generate_keys = stage_generate(
                cfg.SEED_SMILES, settings, session=session, progress=progress
            )
            timings["Generate"] = time.monotonic() - t0
            raw_keys["molmim"] = generate_keys
            generated_df = pd.DataFrame(records)
            store.write_frame(RunStore.GENERATED, generated_df)
        else:
            generated_df = store.read_frame(RunStore.GENERATED)
            if generated_df is None or generated_df.empty:
                raise RuntimeError(
                    "No cached generated.parquet to reuse. Run with --generate first."
                )
            records = generated_df.to_dict("records")
            progress("Generate", 1.0, f"reused {len(records)} cached molecules")

        # -- stage 3: filter --------------------------------------------
        progress("Filter", 0.3, "RDKit descriptors and Lipinski")
        t0 = time.monotonic()
        profiled, kept, counts = stage_filter(records, cfg.SEED_SMILES, settings)
        timings["Filter"] = time.monotonic() - t0
        store.write_frame(RunStore.FILTERED, kept)
        progress("Filter", 1.0, f"{len(kept)} drug-like of {counts.valid} valid")

        # -- stage 4: dock ----------------------------------------------
        hits = stage_rank([])
        if do_dock:
            selected = cf.select_for_docking(kept, settings.dock_top_n)

            # Hosted DiffDock takes the receptor inline, and the full kinase
            # domain is too big for it (measured: ~201 KiB -> HTTP 500, every
            # time). Crop to the binding pocket, which is the better input
            # anyway: DiffDock needs the site, not the whole domain.
            pocket_ref = su.coords_from_block(crystal_ligand or "")
            # Headroom for the ligand SDF and JSON parameters in the same body.
            overhead = 8_192
            receptors: dict[str, str] = {}

            def add_receptor(name: str, pdb_text: str, chain: str | None) -> None:
                if pocket_ref.size == 0:
                    whole = su.atom_records_only(pdb_text, chain)
                    receptors[name] = whole
                    receptor_meta[name] = {
                        "cropped": False, "radius_a": None,
                        "request_bytes": len(whole) + overhead,
                        "note": "No crystal ligand found, so the receptor "
                                "could not be cropped to the pocket.",
                    }
                    return
                crop = su.fit_receptor_to_budget(
                    pdb_text,
                    pocket_ref,
                    overhead_bytes=overhead,
                    max_bytes=settings.dock_max_request_bytes,
                    radii=settings.dock_pocket_radii,
                    chain=chain,
                )
                receptors[name] = crop.pdb
                receptor_meta[name] = {
                    "cropped": crop.cropped,
                    "radius_a": None if crop.radius == float("inf") else crop.radius,
                    "n_residues": crop.n_residues,
                    "request_bytes": crop.request_bytes,
                }

            if cfg.RECEPTOR_EXPERIMENTAL in settings.dock_receptors:
                try:
                    add_receptor(
                        cfg.RECEPTOR_EXPERIMENTAL, experimental_pdb, cfg.TARGET_CHAIN
                    )
                except ValueError as exc:
                    errors.append(f"Could not prepare the experimental receptor: {exc}")

            if cfg.RECEPTOR_ESMFOLD in settings.dock_receptors and fold_result:
                # The predicted model is in its own coordinate frame. Move it
                # into the crystal frame *before* docking rather than
                # transforming poses afterwards: one transform instead of many,
                # and it lets the same crystal-ligand coordinates locate the
                # pocket in both receptors.
                try:
                    superposition = su.ca_superimpose(
                        experimental_pdb, fold_result.pdb, cfg.TARGET_CHAIN, None
                    )
                except ValueError as exc:
                    errors.append(
                        f"Could not superimpose the predicted model onto "
                        f"{cfg.TARGET_PDB_ID} ({exc}), so it was left out of "
                        f"docking -- its pocket cannot be located and its poses "
                        f"would not be comparable with the crystal."
                    )
                else:
                    # DiffDock's `protein` field takes PDB text and has no
                    # mmCIF option, so convert here -- the only place the
                    # format is forced on us. The stored artifact stays mmCIF.
                    aligned = su.transform_pdb(
                        su.to_pdb(fold_result.pdb), superposition
                    )
                    try:
                        add_receptor(cfg.RECEPTOR_ESMFOLD, aligned, None)
                    except ValueError as exc:
                        errors.append(
                            f"Could not prepare the predicted receptor: {exc}"
                        )
                    else:
                        receptor_meta[cfg.RECEPTOR_ESMFOLD]["superposition_rmsd"] = (
                            superposition.rmsd
                        )
                        receptor_meta[cfg.RECEPTOR_ESMFOLD]["n_aligned_ca"] = (
                            superposition.n_atoms
                        )

            if not receptors:
                raise RuntimeError(
                    "No receptor is available to dock into. Enable the "
                    "experimental receptor with --receptors experimental."
                )

            for name, pdb_text in receptors.items():
                store.write_text(RunStore.RECEPTOR_PDB.format(name=name), pdb_text)
            for name, info in receptor_meta.items():
                radius = info.get("radius_a")
                progress(
                    "Dock", 0.05,
                    f"{name} receptor: "
                    + (f"pocket {radius:.0f} A" if radius else "full chain")
                    + f", {info.get('request_bytes', 0) // 1024} KiB request",
                )

            t0 = time.monotonic()
            dock_rows, dock_keys = stage_dock(
                receptors,
                selected,
                settings,
                crystal_ligand_block=crystal_ligand or None,
                # Both receptors are already in the crystal frame, so poses come
                # back directly comparable and need no further transform.
                frame_transforms=None,
                session=session,
                progress=progress,
                store=store,
            )
            timings["Dock"] = time.monotonic() - t0
            raw_keys["diffdock"] = dock_keys

            progress("Rank", 0.8, "Ranking by pose confidence")
            t0 = time.monotonic()
            hits = stage_rank(dock_rows)
            timings["Rank"] = time.monotonic() - t0


        store.write_frame(RunStore.HITS, hits)
        progress("Rank", 1.0, f"{len(hits)} ranked results")

    finally:
        session.close()

    timings["total"] = time.monotonic() - started

    meta: dict[str, object] = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "live",
        "params": settings.public_params(),
        "funnel": counts.as_dict(),
        "sequence_length": len(sequence),
        "mean_confidence": fold_result.mean_confidence if fold_result else None,
        "fold_available": fold_result is not None,
        "fold_format": fold_result.structure_format if fold_result else None,
        "fold_reported_confidence": (
            fold_result.reported_confidence if fold_result else None
        ),
        #: Boltz-2 affinity predictions, when requested. affinity_pred_value is
        #: predicted log(IC50) -- a real affinity estimate, unlike DiffDock's
        #: pose confidence.
        "affinities": dict(fold_result.affinities) if fold_result else {},
        "receptors": receptor_meta,
        "observed_response_schemas": raw_keys,
        "versions": _versions(),
        "errors": errors,
        "stages_run": {
            "fold": True,
            "generate": bool(do_generate),
            "filter": True,
            "dock": bool(do_dock),
        },
    }
    store.write_json(RunStore.TIMINGS, timings)
    store.write_json(RunStore.META, meta)

    return RunReport(
        timings=timings,
        meta=meta,
        hits=hits,
        filtered=kept,
        generated=generated_df,
        errors=errors,
    )
