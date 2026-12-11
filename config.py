"""Configuration for the BioNeMo virtual screening demo.

Everything is env-driven so the same code runs in a CAI session, a CAI Job and a
CAI Application without edits. Importing this module never requires an API key
and never touches the network, so tests and the Streamlit app can import it
freely. ``Settings.require_api_key()`` is what fails loudly, with an actionable
message, at the moment a live call is about to be made.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

#: Load a local ``.env`` for development convenience, so a key can live in a
#: gitignored file instead of being retyped per shell. Two deliberate choices:
#:
#: * ``override=False`` (the default) means a real environment variable always
#:   wins. In Cloudera AI the key comes from project environment variables, and
#:   a stale checked-out ``.env`` must never shadow it.
#: * The import is optional. python-dotenv is a convenience, not a runtime
#:   dependency, so a deployment without it still works -- it just reads the
#:   environment directly.
_ENV_FILE = Path(__file__).resolve().parent / ".env"
try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - convenience only
    pass
else:
    load_dotenv(_ENV_FILE, override=False)

# --------------------------------------------------------------------------
# Public target and seed data (public sources only)
# --------------------------------------------------------------------------

#: EGFR kinase domain. 1M17 is the erlotinib co-crystal structure at 2.6 A.
TARGET_PDB_ID = "1M17"
TARGET_CHAIN = "A"

#: The crystallographic ligand in 1M17 *is* erlotinib, so a predicted erlotinib
#: pose can be scored directly against it. That is what makes the demo's
#: "RMSD to crystal pose" number a real check rather than decoration.
CRYSTAL_LIGAND_RESNAME = "AQ4"

#: Public SMILES for the two seed inhibitors.
SEED_SMILES: dict[str, str] = {
    "erlotinib": "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
    "gefitinib": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
}

#: The seed whose predicted pose can be compared with the crystal ligand.
CRYSTAL_LIGAND_SEED = "erlotinib"

RCSB_FASTA_URL = "https://www.rcsb.org/fasta/entry/{pdb_id}/display"
RCSB_PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

# --------------------------------------------------------------------------
# Folding backends
# --------------------------------------------------------------------------
# NVIDIA retired hosted ESMFold on 2026-08-24; a live call now returns HTTP 404
# ("Function ...: Not found for account") even though its build.nvidia.com page
# still advertises the endpoint. ESM2 and AlphaFold2 are sunset too. OpenFold2
# is the closest surviving drop-in: sequence in, PDB text out.
#
# ESMFold is kept selectable because a self-hosted BioNeMo NIM still serves it,
# and because the hosted endpoint may yet come back.
FOLD_BOLTZ2 = "boltz2"
FOLD_OPENFOLD2 = "openfold2"
FOLD_ESMFOLD = "esmfold"
FOLD_BACKENDS = (FOLD_BOLTZ2, FOLD_OPENFOLD2, FOLD_ESMFOLD)

#: Structure format each backend returns. Boltz-2 emits mmCIF only; the others
#: emit PDB records. We keep whatever the model returned as the canonical
#: artifact and convert to PDB only where DiffDock forces it.
FOLD_FORMATS = {
    FOLD_BOLTZ2: "mmcif",
    FOLD_OPENFOLD2: "pdb",
    FOLD_ESMFOLD: "pdb",
}

FOLD_BACKEND_LABELS = {
    FOLD_BOLTZ2: "Boltz-2 (hosted, mmCIF, can predict affinity)",
    FOLD_OPENFOLD2: "OpenFold2 (hosted; currently failing server-side)",
    FOLD_ESMFOLD: "ESMFold (retired on the hosted tier; self-hosted NIM only)",
}

#: Per-backend (max sequence length, permitted alphabet).
#: OpenFold2 enforces ``^[ARNDCQEGHILKMFPSTWYV]+$`` -- the 20 standard amino
#: acids only, rejecting X/B/U/O/Z, which ESMFold accepted. 1M17 chain A is
#: 333 aa of standard residues, so it satisfies both.
FOLD_LIMITS: dict[str, tuple[int, frozenset[str]]] = {
    # Boltz-2's published contract is maxLength 4096, pattern ^[A-Za-z]+$ --
    # markedly looser than OpenFold2's strict 20-letter alphabet.
    FOLD_BOLTZ2: (4096, frozenset("ABCDEFGHIKLMNPQRSTVWXYZ")),
    FOLD_OPENFOLD2: (1000, frozenset("ARNDCQEGHILKMFPSTWYV")),
    FOLD_ESMFOLD: (1024, frozenset("ACDEFGHIKLMNPQRSTVWYXBOU")),
}

# Retained for backwards compatibility with anything importing these directly.
ESMFOLD_MAX_SEQUENCE = FOLD_LIMITS[FOLD_ESMFOLD][0]
ESMFOLD_ALPHABET = FOLD_LIMITS[FOLD_ESMFOLD][1]

#: Receptors we can dock into. "experimental" is the 1M17 crystal structure with
#: only ATOM records kept (which also removes the AQ4 ligand and waters);
#: "esmfold" is our own predicted structure.
RECEPTOR_EXPERIMENTAL = "experimental"
RECEPTOR_ESMFOLD = "esmfold"
ALL_RECEPTORS = (RECEPTOR_EXPERIMENTAL, RECEPTOR_ESMFOLD)

RECEPTOR_LABELS = {
    RECEPTOR_EXPERIMENTAL: f"Experimental ({TARGET_PDB_ID})",
    RECEPTOR_ESMFOLD: "ESMFold model",
}

STAGE_NAMES = ("Fold", "Generate", "Filter", "Dock", "Rank")

VIEWER_PY3DMOL = "py3dmol"
VIEWER_MOLSTAR = "molstar"


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable run configuration, normally built with :meth:`from_env`."""

    # --- auth / endpoints -------------------------------------------------
    api_key: str | None = None
    base_url: str = "https://health.api.nvidia.com/v1/biology"
    status_url: str = "https://health.api.nvidia.com/v1/status"
    esmfold_path: str = "nvidia/esmfold"
    openfold2_path: str = "openfold/openfold2/predict-structure-from-msa-and-template"
    boltz2_path: str = "mit/boltz2/predict"
    molmim_path: str = "nvidia/molmim/generate"
    diffdock_path: str = "mit/diffdock"

    # --- folding ----------------------------------------------------------
    fold_backend: str = FOLD_BOLTZ2
    #: OpenFold2 runs up to 5 model parameter sets. One is plenty for a demo
    #: and is markedly faster.
    openfold2_models: tuple[int, ...] = (1,)
    openfold2_relax: bool = False
    #: Boltz-2 sampling knobs, named exactly as its request schema does.
    boltz2_recycling_steps: int = 1
    boltz2_sampling_steps: int = 50
    boltz2_diffusion_samples: int = 1
    boltz2_step_scale: float = 1.2
    boltz2_without_potentials: bool = True
    #: Boltz-2 can co-fold a ligand and predict its binding affinity
    #: (log IC50). That is a real affinity number, unlike DiffDock confidence,
    #: so it is worth having -- but it makes the call slower, so it is opt-in.
    boltz2_predict_affinity: bool = False

    # --- HTTP behaviour ---------------------------------------------------
    request_timeout: float = 120.0
    #: How long NVCF should hold the connection open before handing back a
    #: 202 and a request id. Deliberately short: asking for a long hold makes
    #: the gateway block and then answer 504 with an empty body, which tells us
    #: nothing. A short hold gets us a request id in seconds, and
    #: ``/v1/status/{id}`` polling takes it from there with visible progress.
    #: See :attr:`http_timeout`, which is always kept above this.
    poll_seconds: int = 15
    max_retries: int = 5
    backoff_base: float = 2.0
    total_deadline: float = 900.0

    # --- paths ------------------------------------------------------------
    results_dir: Path = Path("results")
    data_dir: Path = Path("data")

    # --- MolMIM generation ------------------------------------------------
    molmim_num_molecules: int = 30
    molmim_algorithm: str = "CMA-ES"
    molmim_property: str = "QED"
    molmim_minimize: bool = False
    molmim_min_similarity: float = 0.5
    molmim_particles: int = 20
    molmim_iterations: int = 10
    molmim_scaled_radius: float = 1.0

    # --- filtering --------------------------------------------------------
    max_lipinski_violations: int = 1

    # --- docking ----------------------------------------------------------
    #: Deliberately small. Hosted endpoints are rate limited and each compound
    #: is docked into every selected receptor, so the total call count is
    #: ``dock_top_n * len(dock_receptors)``.
    dock_top_n: int = 6
    dock_num_poses: int = 10
    dock_time_divisions: int = 20
    dock_steps: int = 18
    dock_receptors: tuple[str, ...] = ALL_RECEPTORS
    #: Hosted DiffDock takes the receptor inline and rejects large bodies with
    #: an opaque HTTP 500. Measured on 1M17: the full 312-residue chain A is a
    #: ~201 KiB request and fails every time; a 60-residue slice at ~35 KiB
    #: succeeds. We therefore crop the receptor to the binding pocket and keep
    #: the serialized body under this budget.
    dock_max_request_bytes: int = 150_000
    #: Radii tried in order, largest first, until the request fits the budget.
    #: 18 A around the AQ4 site is ~161 residues / ~106 KiB on 1M17, which
    #: covers the pocket and its second shell with room to spare.
    dock_pocket_radii: tuple[float, ...] = (22.0, 20.0, 18.0, 16.0, 14.0, 12.0, 10.0)

    # --- app --------------------------------------------------------------
    viewer: str = VIEWER_PY3DMOL

    # --- optional Iceberg sink -------------------------------------------
    cdw_connection_name: str | None = None
    iceberg_table: str = "default.bionemo_screening_hits"

    extra: dict[str, str] = field(default_factory=dict)

    # -- derived -----------------------------------------------------------
    @property
    def esmfold_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.esmfold_path.lstrip('/')}"

    @property
    def openfold2_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.openfold2_path.lstrip('/')}"

    @property
    def http_timeout(self) -> float:
        """Socket timeout for a request, never shorter than the poll window.

        ``NVCF-POLL-SECONDS`` asks the service to hold the connection open
        while the job runs. If the socket timeout is shorter than that, the
        client aborts a request the server is still working on and then retries
        it -- starting a second expensive inference while the first is still
        running. NVIDIA's own snippet pairs a 300s poll with a 400s curl
        ``--max-time``, so the margin matters.
        """
        return max(self.request_timeout, float(self.poll_seconds) + 60.0)

    @property
    def boltz2_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.boltz2_path.lstrip('/')}"

    @property
    def fold_url(self) -> str:
        """Endpoint for the selected folding backend."""
        if self.fold_backend == FOLD_ESMFOLD:
            return self.esmfold_url
        if self.fold_backend == FOLD_OPENFOLD2:
            return self.openfold2_url
        return self.boltz2_url

    @property
    def fold_format(self) -> str:
        """Structure format the selected backend returns: ``mmcif`` or ``pdb``."""
        return FOLD_FORMATS.get(self.fold_backend, "pdb")

    @property
    def fold_limits(self) -> tuple[int, frozenset[str]]:
        return FOLD_LIMITS.get(self.fold_backend, FOLD_LIMITS[FOLD_BOLTZ2])

    @property
    def molmim_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.molmim_path.lstrip('/')}"

    @property
    def diffdock_url(self) -> str:
        return f"{self.base_url.rstrip('/')}/{self.diffdock_path.lstrip('/')}"

    @property
    def iceberg_configured(self) -> bool:
        return bool(self.cdw_connection_name)

    @property
    def expected_dock_calls(self) -> int:
        return self.dock_top_n * max(len(self.dock_receptors), 1)

    def require_api_key(self) -> str:
        """Return the API key, or raise with an actionable message."""
        if not self.api_key:
            raise RuntimeError(
                "NVIDIA_API_KEY is not set. In CAI, add it as a project "
                "environment variable (Project Settings > Advanced), or export "
                "it in your session shell. Get a key at build.nvidia.com."
            )
        return self.api_key

    def with_overrides(self, **kwargs: object) -> "Settings":
        """Return a copy with fields replaced (used by the app sidebar)."""
        return replace(self, **kwargs)  # type: ignore[arg-type]

    def public_params(self) -> dict[str, object]:
        """Everything worth recording in run_meta.json. Never the API key."""
        return {
            "base_url": self.base_url,
            "fold_backend": self.fold_backend,
            "fold_path": self.fold_url.replace(self.base_url.rstrip("/") + "/", ""),
            "esmfold_path": self.esmfold_path,
            "openfold2_path": self.openfold2_path,
            "boltz2_path": self.boltz2_path,
            "fold_format": self.fold_format,
            "boltz2": {
                "recycling_steps": self.boltz2_recycling_steps,
                "sampling_steps": self.boltz2_sampling_steps,
                "diffusion_samples": self.boltz2_diffusion_samples,
                "step_scale": self.boltz2_step_scale,
                "without_potentials": self.boltz2_without_potentials,
                "predict_affinity": self.boltz2_predict_affinity,
            },
            "molmim_path": self.molmim_path,
            "diffdock_path": self.diffdock_path,
            "target_pdb_id": TARGET_PDB_ID,
            "target_chain": TARGET_CHAIN,
            "seeds": sorted(SEED_SMILES),
            "molmim": {
                "num_molecules": self.molmim_num_molecules,
                "algorithm": self.molmim_algorithm,
                "property_name": self.molmim_property,
                "minimize": self.molmim_minimize,
                "min_similarity": self.molmim_min_similarity,
                "particles": self.molmim_particles,
                "iterations": self.molmim_iterations,
                "scaled_radius": self.molmim_scaled_radius,
            },
            "max_lipinski_violations": self.max_lipinski_violations,
            "dock": {
                "top_n": self.dock_top_n,
                "num_poses": self.dock_num_poses,
                "time_divisions": self.dock_time_divisions,
                "steps": self.dock_steps,
                "receptors": list(self.dock_receptors),
                "max_request_bytes": self.dock_max_request_bytes,
                "pocket_radii": list(self.dock_pocket_radii),
            },
            "viewer": self.viewer,
            "iceberg_table": self.iceberg_table if self.iceberg_configured else None,
        }

    @classmethod
    def from_env(cls) -> "Settings":
        radii_raw = _env_str(
            "DOCK_POCKET_RADII",
            ",".join(str(r) for r in cls.dock_pocket_radii),
        )
        try:
            pocket_radii = tuple(
                sorted(
                    (float(part) for part in radii_raw.split(",") if part.strip()),
                    reverse=True,
                )
            )
        except ValueError:
            pocket_radii = cls.dock_pocket_radii
        if not pocket_radii:
            pocket_radii = cls.dock_pocket_radii

        receptors_raw = _env_str("DOCK_RECEPTORS", ",".join(ALL_RECEPTORS))
        receptors = tuple(
            r.strip().lower()
            for r in receptors_raw.split(",")
            if r.strip().lower() in ALL_RECEPTORS
        ) or ALL_RECEPTORS

        viewer = _env_str("VIEWER", VIEWER_PY3DMOL).strip().lower()
        if viewer not in {VIEWER_PY3DMOL, VIEWER_MOLSTAR}:
            viewer = VIEWER_PY3DMOL

        backend = _env_str("FOLD_BACKEND", FOLD_BOLTZ2).strip().lower()
        if backend not in FOLD_BACKENDS:
            backend = FOLD_BOLTZ2

        return cls(
            api_key=os.environ.get("NVIDIA_API_KEY") or None,
            base_url=_env_str("BIONEMO_BASE_URL", cls.base_url),
            status_url=_env_str("BIONEMO_STATUS_URL", cls.status_url),
            esmfold_path=_env_str("ESMFOLD_PATH", cls.esmfold_path),
            openfold2_path=_env_str("OPENFOLD2_PATH", cls.openfold2_path),
            boltz2_path=_env_str("BOLTZ2_PATH", cls.boltz2_path),
            boltz2_sampling_steps=_env_int(
                "BOLTZ2_SAMPLING_STEPS", cls.boltz2_sampling_steps
            ),
            boltz2_diffusion_samples=_env_int(
                "BOLTZ2_DIFFUSION_SAMPLES", cls.boltz2_diffusion_samples
            ),
            boltz2_predict_affinity=_env_bool(
                "BOLTZ2_PREDICT_AFFINITY", cls.boltz2_predict_affinity
            ),
            fold_backend=backend,
            molmim_path=_env_str("MOLMIM_PATH", cls.molmim_path),
            diffdock_path=_env_str("DIFFDOCK_PATH", cls.diffdock_path),
            request_timeout=_env_float("BIONEMO_TIMEOUT", cls.request_timeout),
            poll_seconds=_env_int("BIONEMO_POLL_SECONDS", cls.poll_seconds),
            max_retries=_env_int("BIONEMO_MAX_RETRIES", cls.max_retries),
            total_deadline=_env_float("BIONEMO_DEADLINE", cls.total_deadline),
            results_dir=Path(_env_str("RESULTS_DIR", "results")),
            data_dir=Path(_env_str("DATA_DIR", "data")),
            molmim_num_molecules=_env_int(
                "MOLMIM_NUM_MOLECULES", cls.molmim_num_molecules
            ),
            molmim_min_similarity=_env_float(
                "MOLMIM_MIN_SIMILARITY", cls.molmim_min_similarity
            ),
            molmim_particles=_env_int("MOLMIM_PARTICLES", cls.molmim_particles),
            molmim_iterations=_env_int("MOLMIM_ITERATIONS", cls.molmim_iterations),
            max_lipinski_violations=_env_int(
                "MAX_LIPINSKI_VIOLATIONS", cls.max_lipinski_violations
            ),
            dock_top_n=_env_int("DOCK_TOP_N", cls.dock_top_n),
            dock_num_poses=_env_int("DOCK_NUM_POSES", cls.dock_num_poses),
            dock_time_divisions=_env_int(
                "DOCK_TIME_DIVISIONS", cls.dock_time_divisions
            ),
            dock_steps=_env_int("DOCK_STEPS", cls.dock_steps),
            dock_receptors=receptors,
            dock_max_request_bytes=_env_int(
                "DOCK_MAX_REQUEST_BYTES", cls.dock_max_request_bytes
            ),
            dock_pocket_radii=pocket_radii,
            viewer=viewer,
            cdw_connection_name=os.environ.get("CDW_CONNECTION_NAME") or None,
            iceberg_table=_env_str("ICEBERG_TABLE", cls.iceberg_table),
        )


def get_settings() -> Settings:
    """Build a fresh :class:`Settings` from the current environment."""
    return Settings.from_env()
