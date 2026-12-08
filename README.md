# Drug discovery virtual screening on Cloudera AI

A demo pipeline that screens analogs of two EGFR inhibitors using **only
NVIDIA-hosted BioNeMo endpoints** and public data, with a Streamlit app that has
a visual at every stage.

```
fold target → generate analogs → filter for drug-likeness → dock → rank → save
  ESMFold        MolMIM             RDKit                   DiffDock   parquet
```

Runs on a **CPU-only** Cloudera AI (CAI) session, Python 3.10+. There is no GPU
requirement and no local NIM container: all three models are called as hosted
APIs.

## Why this demo holds up technically

The target is **EGFR kinase, PDB `1M17`** — and `1M17`'s crystallographic ligand
`AQ4` *is* erlotinib, one of our two seed molecules. So the pipeline can be
checked against ground truth: dock erlotinib back into its own crystal structure
and measure the RMSD of the predicted pose against the experimentally observed
one. Under about 2 Å is the usual redocking success threshold, and the app
reports the number directly.

Two details make that number honest rather than decorative:

- **RMSD is measured in place.** We use RDKit's `CalcRMS`, not `GetBestRMS`.
  `GetBestRMS` superimposes the two molecules before measuring, which would
  report a near-zero RMSD even for a pose docked into completely the wrong
  pocket.
- **Superposition pairs residues by sequence alignment.** The folded sequence
  covers all 333 residues; the crystal structure is missing whatever was
  disordered and numbers its residues in EGFR's own numbering (~695+). Pairing
  CA atoms by index or by residue id would silently compare the wrong residues.

Compounds are docked into **both** receptors — the experimental structure and
our own ESMFold model — and the ESMFold-frame poses are transformed into the
crystal frame first, so the two sets of numbers are comparable.

## The five stages

| Stage | Service | What it does |
|---|---|---|
| 1 Fold | hosted **OpenFold2** | EGFR sequence → predicted structure. Per-residue confidence is in the PDB B-factor column. |
| 2 Generate | hosted **MolMIM** | CMA-ES search around each seed, optimising QED. |
| 3 Filter | local **RDKit** | MW, LogP, HBD, HBA, TPSA, QED; dedupe by canonical SMILES; keep ≤ 1 Lipinski violation. |
| 4 Dock | hosted **DiffDock** | Top compounds by QED, into both receptors, keeping every pose. |
| 5 Rank | local | Sort by pose confidence, write parquet, optionally write Iceberg. |

The `stage_*` functions in [pipeline.py](pipeline.py) are stateless — explicit
inputs, returned values, no hidden state and no caching inside — so they can be
exposed as LLM tools unchanged.

> **DiffDock confidence is a pose-quality score, not a binding affinity.** The
> app labels it that way everywhere. Do not present it as potency.

## Caching: the demo never needs a live API call

Every stage persists to `results/`:

| File | Contents |
|---|---|
| `target.pdb` | experimental 1M17, from RCSB |
| `esmfold.pdb` | the ESMFold prediction |
| `crystal_ligand.pdb` | the `AQ4` HETATM block, for the pose overlay |
| `generated.parquet` | every molecule MolMIM returned, with scores |
| `filtered.parquet` | descriptors, per-rule Lipinski passes, similarity |
| `hits.parquet` | ranked results with all pose SDFs and all confidences |
| `timings.json` | per-stage wall-clock time |
| `run_meta.json` | timestamp, every parameter, observed response schemas, versions |

The app reads these and shows either **`Cached run <timestamp>`** or
**`Live run`**. Build a cached run once, and the live demo is immune to a
rate limit, an expired key or conference wifi.

`results/` and `data/` are gitignored. To ship a demo-ready repo, run the
pipeline once and commit the artifacts deliberately (for example on a
`demo-data` branch).

## Quick start (local)

```bash
python -m venv .venv && . .venv/Scripts/activate   # Windows
pip install -r requirements.txt

export NVIDIA_API_KEY=...        # from build.nvidia.com

python smoke_test.py             # validate the key, ~1 min
python run_pipeline.py           # full run; writes results/
streamlit run app.py
```

Without a key the app still starts and every tab shows an empty state, so you
can check the layout before you have credentials.

## Cloudera AI setup

1. **Create the project from Git.** New Project → Git → this repository URL.
   Runtime: any Python 3.10+ **CPU** runtime (no GPU needed).

2. **Set project environment variables.** Project Settings → Advanced:

   | Variable | Required | Notes |
   |---|---|---|
   | `NVIDIA_API_KEY` | yes, for live runs | from build.nvidia.com |
   | `CDW_CONNECTION_NAME` | no | CAI Spark data connection name; unset ⇒ Iceberg write skipped cleanly |
   | `ICEBERG_TABLE` | no | defaults to `default.bionemo_screening_hits` |

   Other tuning variables are listed in [.env.example](.env.example).

3. **Install dependencies** in a session terminal:

   ```bash
   pip install -r requirements.txt
   ```

4. **Validate the key** before you rely on it:

   ```bash
   python smoke_test.py
   ```

   `--dump-raw` also saves each raw JSON response under `results/raw/`, which is
   how you confirm the two response schemas NVIDIA does not document (see
   "Unverified" below).

5. **Build a cached run:**

   ```bash
   python run_pipeline.py --generate --dock
   ```

6. **Create a Job** (Jobs → New Job) with script `run_pipeline.py`, arguments
   `--generate --dock`, a CPU resource profile, and the same environment
   variables. Schedule it or run it manually to refresh the cache.

7. **Create an Application** (Applications → New Application) with script
   `launch_app.py`. It binds Streamlit to `127.0.0.1` on `$CDSW_APP_PORT`, which
   is what CAI proxies.

## Rate limits and batch sizes

Free-tier limits are not documented anywhere we could find, so the defaults are
deliberately conservative. Docking is the expensive stage and the call count is
`DOCK_TOP_N × len(DOCK_RECEPTORS)`:

```
DOCK_TOP_N=6, DOCK_RECEPTORS=experimental,esmfold  →  12 DiffDock calls
```

The sidebar shows the call count before you start a live run. To halve it, dock
into one receptor: `--receptors experimental`.

The client retries 429 and 5xx with exponential backoff (honouring
`Retry-After`), handles HTTP 202 by polling `/v1/status/{NVCF-REQID}`, follows a
302 for large results, and enforces both a retry cap and an overall deadline.

## Tests

```bash
pytest -q        # 150 tests, no network required
```

Covered: RDKit filters and the Lipinski boundary; response parsing for all three
endpoints including MolMIM's JSON-**string** `molecules` field and both DiffDock
namings; a 202 → poll → 200 sequence and 429/503 retries; superposition and
in-place pose RMSD (with a regression guard against re-aligning); the MCS
highlight helper; and `RunStore` caching including nested parquet columns.

## Verified vs unverified API details

Endpoint paths and **request** schemas were read from the live API reference on
build.nvidia.com rather than from memory:

| Model | Hosted path | Request |
|---|---|---|
| OpenFold2 | `POST /v1/biology/openfold/openfold2/predict-structure-from-msa-and-template` | `{"sequence": str}`, ≤ 1000, strict 20-AA alphabet; optional `selected_models`, `relax_prediction` |
| ESMFold | `POST /v1/biology/nvidia/esmfold` | `{"sequence": str}`, ≤ 1024 chars — **retired, returns 404** |
| MolMIM | `POST /v1/biology/nvidia/molmim/generate` | `smi`, `algorithm`, `num_molecules` 1–100, `iterations`, `property_name`, `particles`, `minimize`, `min_similarity`, `scaled_radius` |
| DiffDock | `POST /v1/biology/mit/diffdock` | `protein`, `ligand`, `ligand_file_type`, `num_poses` ≤ 100, `time_divisions` 3–20, `steps` ≤ 18, `save_trajectory`, `is_staged` |

### Hosted ESMFold is retired — this project uses OpenFold2

NVIDIA retired hosted ESMFold on **2026-08-24**. A live call with a valid key
now returns:

```
HTTP 404 {"detail":"Function 'a68c59e0-...': Not found for account '...'"}
```

That is the sunset, not an entitlement or path problem — the same key gets HTTP
200 from MolMIM. The build.nvidia.com page still advertises the endpoint and is
simply stale. ESM2 (08/24/2026) and AlphaFold2 / AlphaFold2-Multimer
(09/24/2026) are sunset as well, and there is no public ESMFold container
either, only "Apply to Self-Host".

So **the default folding backend is OpenFold2**, the closest surviving drop-in:
sequence in, PDB text out. Set `FOLD_BACKEND=esmfold` to point stage 1 at a
self-hosted BioNeMo NIM, or if the hosted endpoint ever returns.

Two differences from ESMFold that the code enforces locally, so you get a clear
message instead of a server-side 422:

- **Alphabet**: OpenFold2 accepts only the 20 standard amino acids
  (`^[ARNDCQEGHILKMFPSTWYV]+$`), rejecting `X/B/U/O/Z` which ESMFold allowed.
- **Length**: 1000 residues rather than 1024.

1M17 chain A is 333 residues of standard amino acids, so it satisfies both; a
test asserts this, because the demo cannot fold its own target otherwise.

OpenFold2 also returns a scalar model confidence of its own, surfaced as
`FoldResult.reported_confidence` and kept distinct from the per-residue
B-factor values. It reports some failures **in-band with HTTP 200** via
`of2_nim_handled_error_message`, which the parser checks first.

Other live hosted folders, if you want to swap: **Boltz-2**
(`/v1/biology/mit/boltz2/predict`, returns mmCIF, can also predict binding
affinity) and **OpenFold3** (`/v1/biology/openfold/openfold3/predict`). Both
would need mmCIF handling, which this project does not have.

**Stage 1 is non-fatal.** If folding fails for any reason, the run records it,
drops the `esmfold` receptor from docking, and the Fold tab falls back to the
experimental structure — stages 2-5 are unaffected.

**Not verifiable without a live key** — the code reads every documented spelling
and records which one it saw in `run_meta.json` under
`observed_response_schemas`:

- **OpenFold2's response**, confirmed only from its published OpenAPI spec, not
  from a live call. The parser reads
  `structures_in_ranked_order[0].structure` and falls back to the ESMFold
  shapes. Whether the hosted endpoint runs its own MSA search when no
  `alignments` are supplied is also unconfirmed — it may affect quality.
- **DiffDock's response field names.** The self-hosted docs and NVIDIA's
  notebooks use `ligand_positions` / `position_confidence`; the hosted model
  card says `docked_ligand` / `pose_confidence`. Both are handled.
- **Whether any of the three ever returns 202.** Only AlphaFold2's page
  documents the polling pattern. We implement it defensively.
- **Actual free-tier rate and credit limits**, and DiffDock's max payload size.
- **Whether hosted MolMIM accepts `min_similarity` above 0.7.** The hosted spec
  says 0–1; the self-hosted docs cap it at 0.7. The default is 0.5, inside both.

Run `python smoke_test.py --dump-raw` once and the first four of these resolve
from the saved responses.

## Layout

```
config.py            env-driven settings; importing it never needs a key
bionemo_client.py    HTTP: auth, 202/302 handling, backoff; one fn per endpoint
chem_filters.py      RDKit descriptors, dedupe, Lipinski
structure_utils.py   PDB surgery, sequence-aligned superposition, pose RMSD
viz.py               every figure and viewer helper (no Streamlit imports)
pipeline.py          stateless stages + RunStore caching + orchestration
iceberg_io.py        optional Iceberg sink; skips cleanly off-platform
app.py               Streamlit, one tab per stage
run_pipeline.py      CLI entrypoint (CAI Job)
launch_app.py        Streamlit on $CDSW_APP_PORT (CAI Application)
smoke_test.py        one tiny call per endpoint, pass/fail
```

## Data handling

Public data only. The pipeline sends the **public** EGFR sequence and structure
(RCSB `1M17`) and public or generated SMILES to NVIDIA-hosted endpoints at
`health.api.nvidia.com`. The app states this on screen. No proprietary data is
transmitted, and the API key is read from the environment and never logged or
written to `run_meta.json`.

The 3D viewer defaults to **py3Dmol** (current, zero-dependency, pure wheel).
`streamlit-molstar` is supported via `VIEWER=molstar` but is not installed by
default — its last release was January 2024 and it ships as an sdist. If it is
selected but missing, the app falls back to py3Dmol and says so.

## Installing in a Cloudera AI runtime

`pip install -r requirements.txt` in a CAI session may print dependency
conflicts against the runtime's preinstalled `mlflow-skinny`. There are two,
and only one of them is ours:

- **`packaging`** — ours. `altair` and `plotly` depend on it unpinned, so pip
  would otherwise upgrade it past the `packaging<25` that `mlflow-skinny`
  requires. `requirements.txt` caps it, and nothing here needs a newer one.
- **`protobuf`** — **not** ours and pre-existing. The runtime ships protobuf
  7.34, which `mlflow-skinny 2.19` rejects (`protobuf<6`). It does not appear in
  pip's "Successfully installed" list, because nothing in this project installs
  or upgrades it: the conflict is already there on a clean runtime.

Neither affects this project, which imports neither mlflow nor protobuf.

If you *do* need mlflow working in the same project, there is a version that
satisfies both — Streamlit asks for `protobuf<8,>=5.26.1` and mlflow for
`protobuf<6,>=3.12.0`, so the 5.x series is inside both ranges:

```bash
pip install "protobuf>=5.26.1,<6"
```

That installs into `~/.local`, shadowing the runtime copy, and is undone by
`pip uninstall protobuf`. It is not needed for this demo, and it changes a
package other things in the runtime may rely on, so only do it deliberately.

### Verified version matrix

Tested against the versions a CAI Python 3.10 runtime actually resolves — full
test suite green, and the app renders with and without a cached run:

| | version |
|---|---|
| Python | 3.10 (also developed on 3.12) |
| streamlit | 1.65.0 |
| pandas | 2.3.3 (also 3.1.2) |
| rdkit | 2026.09.2 |
| pyarrow | 25.0.1 |
| plotly | 7.2.0 |
| numpy | 2.2.6 |
| packaging | 24.2 |
