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
| Boltz-2 | `POST /v1/biology/mit/boltz2/predict` | `polymers`, `ligands`, `recycling_steps`, `sampling_steps`, `diffusion_samples`, `step_scale`, `without_potentials`; sequence ≤ 4096, `^[A-Za-z]+$` |
| ESMFold | `POST /v1/biology/nvidia/esmfold` | `{"sequence": str}`, ≤ 1024 chars — **retired, returns 404** |
| MolMIM | `POST /v1/biology/nvidia/molmim/generate` | `smi`, `algorithm`, `num_molecules` 1–100, `iterations`, `property_name`, `particles`, `minimize`, `min_similarity`, `scaled_radius` |
| DiffDock | `POST /v1/biology/mit/diffdock` | `protein`, `ligand`, `ligand_file_type`, `num_poses` ≤ 100, `time_divisions` 3–20, `steps` ≤ 18, `save_trajectory`, `is_staged` |

### Folding backend: Boltz-2 by default, because the other two are unavailable

Stage 1 is pluggable via `FOLD_BACKEND`. The default is **Boltz-2**, after both
alternatives turned out to be unusable on the hosted tier:

| Backend | Hosted status | Output |
|---|---|---|
| **Boltz-2** (default) | live | mmCIF, optional binding affinity |
| OpenFold2 | **HTTP 500, CUDA fault** | PDB |
| ESMFold | **HTTP 404, retired 2026-08-24** | PDB |

**ESMFold** was retired on 2026-08-24. A live call with a valid key returns
`404 {"detail":"Function 'a68c59e0-...': Not found for account '...'"}` while
the same key gets 200 from MolMIM, so it is the sunset rather than an
entitlement problem. It is absent from build.nvidia.com's own biology
catalogue. ESM2 (08/24/2026) and AlphaFold2 / AlphaFold2-Multimer (09/24/2026)
are sunset too, and there is no public ESMFold container -- only "Apply to
Self-Host". `FOLD_BACKEND=esmfold` still works against a self-hosted NIM.

**OpenFold2** faults server-side. Every request returns:

```
HTTP 500 {"error":"Internal Server Error, at /biology/openfold/openfold2/
predict-structure-from-msa-and-template: CUDA error: unspecified launch failure"}
```

Deterministic across retries, and reproducible in **NVIDIA's own playground**
(`build.nvidia.com/openfold/openfold2` → Experience → View Examples →
Generate), which returns the same 500. That rules out our request, our auth and
our schema: it is a GPU fault in their deployment, with no client-side
workaround. The backend stays selectable for when it is fixed.

**Boltz-2** request and response schemas, verified against its published
OpenAPI spec and NVIDIA's own snippet:

- Request: `polymers: [{id, molecule_type, sequence, msa}]`, optional
  `ligands: [{id, smiles, predict_affinity}]`, plus `recycling_steps`,
  `sampling_steps`, `diffusion_samples`, `step_scale`, `without_potentials`.
  Sequence limits are `maxLength 4096`, `pattern ^[A-Za-z]+$` — far looser than
  OpenFold2's strict 20-letter alphabet.
- Response: `structures: [{structure, format, name, source}]` with `format` a
  const `"mmcif"`, `confidence_scores: [float]`, `ptm_scores`, and
  `affinities: {ligand_id: {affinity_pred_value, affinity_probability_binary}}`
  where `affinity_pred_value` is **predicted log(IC50)**.

Boltz-2 takes an MSA per polymer. NVIDIA's own example passes the query
sequence as a single-row a3m alignment, so that is what we send — explicit
single-sequence mode rather than omission. `BOLTZ2_PREDICT_AFFINITY=true`
co-folds the seed ligand and returns an affinity estimate; it is off by default
because it makes the call slower.

### Socket timeout must exceed the poll window

`NVCF-POLL-SECONDS` asks the service to hold the connection open while the job
runs instead of returning 202 straight away. If the socket timeout is shorter
than that window, the client aborts a request the server is still working on --
and then retries it, starting a second billable inference while the first is
still running.

Boltz-2 hit exactly this: a 120s socket timeout against `NVCF-POLL-SECONDS:
300` produced `ReadTimeout` and a retry loop, with no error from the service at
all. NVIDIA's own snippet pairs a 300s poll with a 400s curl `--max-time`.

So `Settings.http_timeout` is derived, not configured: `max(request_timeout,
poll_seconds + 60)`.

**But the long hold was the wrong approach entirely.** With
`NVCF-POLL-SECONDS: 300` the gateway blocked and then answered `504` with an
empty body after minutes -- no progress, no diagnosis, and a retry loop that
multiplied the wait. NVCF has an async path for this: ask for a *short* hold,
get `202` plus an `NVCF-REQID` within seconds, then poll
`GET /v1/status/{id}`. That is what `_resolve` has always implemented; the long
poll window had disabled it.

`poll_seconds` therefore defaults to **15**, not 300. Requests that finish
quickly still return 200 directly; slower ones hand back a request id and the
poll loop reports progress as it goes.

Retry budgets are split by what the failure means:

| Failure | Budget | Why |
|---|---|---|
| Connection error | `max_retries` | Nothing reached the service; retrying is free |
| 500, 502, 503, 429 | `max_retries` | Usually deterministic; cheap to confirm |
| 408, 504, read timeout | `TIMEOUT_RETRIES` (1) | Job may be running upstream with no id to reattach to; each retry is another billable inference |

### mmCIF is the stored format; PDB only where DiffDock forces it

Boltz-2 returns mmCIF, which is the better format: PDB's fixed-width records
cannot express more than 99,999 atoms, 9,999 residues per chain or
multi-character chain ids, and mmCIF carries richer typed metadata. So the
mmCIF is what gets stored, and what gets rendered — **3Dmol.js has a
first-class `cif` parser**, and its CIF reader populates `B_iso_or_equiv` into
the atom's `b` field, the same field `prop: 'b'` colouring reads. The
confidence cartoon therefore works on mmCIF with no conversion at all.

Conversion happens in exactly one place: **DiffDock's `protein` field takes PDB
text and has no mmCIF option**, so `structure_utils.to_pdb` converts at that
boundary. It reads the `_atom_site` loop directly rather than going through
`Bio.PDB.MMCIFParser`, which requires columns (`label_alt_id`) that a minimally
written file may omit. Verified against RCSB's own `1M17.cif` versus
`1M17.pdb`: 2512/2512 ATOM lines, **0.0000 Å** maximum coordinate deviation,
identical B-factors, and the `AQ4` ligand intact at 29 atoms. A structure past
PDB's limits raises rather than silently writing corrupt columns.

**Stage 1 is non-fatal.** If folding fails for any reason, the run records it,
drops the predicted receptor from docking, and the Fold tab falls back to the
experimental structure — clearly labelled, with a note that crystallographic
B-factors are not prediction confidence. Stages 2-5 are unaffected.

**Folding an arbitrary sequence**: the Fold tab has a "Fold your own sequence"
panel — paste one-letter codes, get a structure and a download. It is separate
from the pipeline on purpose: the pipeline's pose-vs-crystal validation only
means something for EGFR/1M17, so an arbitrary sequence gets the structure and
no claims beyond it.

### DiffDock takes the receptor inline, so the receptor is cropped to the pocket

Hosted DiffDock rejects a large request body with an opaque `HTTP 500` and no
message about size. Measured against the live endpoint:

| Receptor | ATOM lines | Request | Result |
|---|---|---|---|
| 1M17 chain A, whole | 2512 | ~201 KiB | **HTTP 500**, 5/5 attempts |
| First 60 residues | 463 | ~35 KiB | **200**, 1 pose, confidence returned |

The fix is also the scientifically correct input: DiffDock needs the binding
site, not the whole kinase domain. `structure_utils.fit_receptor_to_budget`
keeps **whole residues with any atom within radius R of the `AQ4` crystal
ligand**, trying `DOCK_POCKET_RADII` largest-first until the serialized body
fits `DOCK_MAX_REQUEST_BYTES` (default 150 000). On 1M17 that lands on 22 Å —
204 residues, ~138 KiB. A receptor small enough to fit is sent whole and not
cropped at all. Measured crop sizes:

```
 radius   residues   ATOM lines   request
   30 A      290        2339      187 KiB
   25 A      243        1964      158 KiB
   22 A      204        1646      134 KiB   <- selected
   18 A      161        1298      106 KiB
   14 A      114         921       77 KiB
   10 A       64         506       44 KiB
```

**The predicted model is superimposed onto the crystal *before* docking**, not
afterwards. One transform on the receptor instead of one per pose, it lets the
same crystal-ligand coordinates locate the pocket in both receptors, and poses
from either receptor come back already in the crystal frame, so their
pose-vs-crystal RMSDs are directly comparable. The CA RMSD and the number of
aligned residues are recorded in `run_meta.json` under `receptors` and shown in
the Dock tab.

Each receptor block actually sent is persisted as
`results/receptor_<name>.pdb`, and the Dock tab renders that file rather than
rebuilding the crop — what you see is what was docked into.

### Response schemas: verified live

Confirmed from real responses (`smoke_test.py --dump-raw`), not from docs:

- **MolMIM** returns `molecules` as a **JSON-encoded string** of
  `{sample, score}` objects, with `score_type: "QED"`. The plain
  `generated: [smiles]` shape the self-hosted NIM docs describe is also handled.
- **DiffDock** returns `ligand_positions` (list of SDF strings) and
  `position_confidence` (list of float), plus `status`. The `docked_ligand` /
  `pose_confidence` spelling from the hosted model card is also handled.

**Still not verifiable without further live work** — the code reads every
documented spelling and records which one it saw in `run_meta.json` under
`observed_response_schemas`:

- **OpenFold2's response shape.** The endpoint currently fails server-side (see
  below), so the parser's `structures_in_ranked_order[0].structure` reading
  comes from the published OpenAPI spec only. Whether the hosted endpoint runs
  its own MSA search when no `alignments` are supplied is also unconfirmed — it
  may affect quality.
- **Whether any of the endpoints ever returns 202.** Only AlphaFold2's page
  documents the polling pattern. We implement it defensively; every live call
  so far has been synchronous.
- **Actual free-tier rate and credit limits.**
- **DiffDock's exact payload ceiling.** Bracketed between 35 KiB (works) and
  201 KiB (fails); 138 KiB is below the default budget but has not itself been
  confirmed against the live endpoint.
- **Whether hosted MolMIM accepts `min_similarity` above 0.7.** The hosted spec
  says 0–1; the self-hosted docs cap it at 0.7. The default is 0.5, inside both.

### Hosted OpenFold2 is currently failing server-side

Every call, including a 73-byte request with a 33-residue sequence, returns:

```
HTTP 500 {"error":"Internal Server Error, at /biology/openfold/openfold2/
predict-structure-from-msa-and-template: CUDA error: unspecified
launch failure ..."}
```

Deterministic across 5 retries. This is a GPU fault inside NVIDIA's deployment,
not a payload, auth or schema problem on our side — there is nothing to fix
here, and no workaround from the client. Because stage 1 is non-fatal the rest
of the pipeline runs regardless: the Fold tab falls back to the experimental
`1M17` structure (labelled as such, with a note that crystallographic B-factors
are not prediction confidence) and docking uses the experimental receptor.

If it stays broken, `FOLD_BACKEND=esmfold` points stage 1 at a self-hosted NIM,
and Boltz-2 / OpenFold3 are the hosted alternates — both return mmCIF, which
this project does not yet parse.

## Layout

```
config.py            env-driven settings; importing it never needs a key
bionemo_client.py    HTTP: auth, 202/302 handling, backoff; one fn per endpoint
chem_filters.py      RDKit descriptors, dedupe, Lipinski
structure_utils.py   PDB/mmCIF surgery, pocket cropping, superposition, RMSD
viz.py               every figure and viewer helper (no Streamlit imports)
pipeline.py          stateless stages + RunStore caching + orchestration
iceberg_io.py        optional Iceberg sink; skips cleanly off-platform
app.py               Streamlit, one tab per stage
run_pipeline.py      CLI entrypoint (CAI Job)
launch_app.py        Streamlit on $CDSW_APP_PORT (CAI Application)
smoke_test.py        one tiny call per endpoint, pass/fail
```

## Supplying the API key

`NVIDIA_API_KEY` is read from the environment. It is never logged, never
written to `run_meta.json` (`Settings.public_params()` excludes it), and the
smoke test prints only its character count.

**In Cloudera AI**: add it as a project environment variable
(Project Settings > Advanced). Nothing else is needed.

**Locally**: copy `.env.example` to `.env` and put the key there. `.env` is
gitignored (`*.env`, with `!.env.example` kept), and a real environment
variable always overrides it, so a checked-out `.env` can never shadow the
project environment variables CAI injects. `python-dotenv` is an optional
import -- a deployment without it reads the environment directly.

For a shell-only approach that touches no disk and leaves no history entry:

```powershell
$s = Read-Host -AsSecureString "NVIDIA_API_KEY"
$env:NVIDIA_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto(
  [Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))
Remove-Variable s
```

Prefer a separate key for local development so it can be revoked without
touching the deployment. Avoid `setx`, which writes the key to your user
registry hive in plaintext and exposes it to every process running as you.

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
