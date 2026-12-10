"""Streamlit app: one tab per pipeline stage, each with its own visual.

Everything renders from ``results/`` so a demo never depends on a fresh API
call. The sidebar can trigger a live run, but the tabs do not require one.
"""

from __future__ import annotations

import html as html_lib
import io
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

import bionemo_client as client
import chem_filters as cf
import config as cfg
import iceberg_io
import pipeline
import structure_utils as su
import viz
from config import Settings

logging.basicConfig(level=logging.WARNING)

st.set_page_config(
    page_title="BioNeMo Virtual Screening",
    page_icon="🧬",
    layout="wide",
)

DATA_NOTE = (
    "This demo sends the **public** EGFR sequence and structure (RCSB "
    f"{cfg.TARGET_PDB_ID}) and public or generated SMILES to **NVIDIA-hosted "
    "endpoints** at health.api.nvidia.com. No proprietary data is transmitted."
)

POSE_QUALITY_NOTE = (
    "DiffDock confidence is a **pose-quality** score: how plausible the "
    "predicted geometry is. It is **not** a binding affinity and must not be "
    "read as potency."
)


# --------------------------------------------------------------------------
# Theme and viewer plumbing
# --------------------------------------------------------------------------


def as_list(value) -> list:
    """Coerce a cached nested cell to a list.

    Parquet round-trips list columns as numpy arrays, and ``array or []`` raises
    ValueError on an array with more than one element, so truthiness cannot be
    used here.
    """
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        return list(value)
    except TypeError:
        return []


def is_dark() -> bool:
    try:
        return str(st.context.theme.type).lower() == "dark"
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def molstar_available() -> bool:
    try:
        import streamlit_molstar  # noqa: F401

        return True
    except Exception:
        return False


def resolve_viewer(requested: str) -> tuple[str, str | None]:
    """Return the viewer actually used, plus a note if we had to fall back."""
    if requested == cfg.VIEWER_MOLSTAR:
        if molstar_available():
            return cfg.VIEWER_MOLSTAR, None
        return (
            cfg.VIEWER_PY3DMOL,
            "streamlit-molstar is not installed, so the viewer fell back to "
            "py3Dmol. Install it with `pip install streamlit-molstar` to use Mol*.",
        )
    return cfg.VIEWER_PY3DMOL, None


def render_html(html: str, height: int) -> None:
    """Embed a self-contained HTML document that needs its own JavaScript.

    ``st.components.v1.html`` sandboxes the markup in an iframe and takes a
    pixel height, which is what the 3Dmol.js viewers need: several viewers on
    one page would otherwise collide over element ids. ``st.html`` inlines
    instead and has no height, and ``st.iframe`` only takes a URL, so neither
    is a drop-in replacement. The component API is deprecated though, so fall
    back to ``st.html`` if a future Streamlit removes it.
    """
    component = getattr(getattr(st, "components", None), "v1", None)
    if component is not None and hasattr(component, "html"):
        component.html(html, height=height, scrolling=False)
        return
    st.html(html, unsafe_allow_javascript=True)  # pragma: no cover


def show_structure(
    html: str, height: int = 500, molstar_pdb: str | None = None, viewer: str = "py3dmol"
) -> None:
    """Render a 3D view, using Mol* when it is available and selected."""
    if viewer == cfg.VIEWER_MOLSTAR and molstar_pdb:
        try:
            from streamlit_molstar import st_molstar_content

            st_molstar_content(molstar_pdb, "pdb", height=height)
            return
        except Exception as exc:
            st.caption(f"Mol* failed ({exc}); showing py3Dmol instead.")
    render_html(html, height)


# --------------------------------------------------------------------------
# Cache loading
# --------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_run(results_dir: str, _token: float) -> pipeline.CachedRun:
    return pipeline.RunStore(Path(results_dir)).load()


def cache_token(results_dir: Path) -> float:
    """Newest mtime in results/, so the cache invalidates after a new run."""
    directory = Path(results_dir)
    if not directory.exists():
        return 0.0
    times = [p.stat().st_mtime for p in directory.glob("*") if p.is_file()]
    return max(times) if times else 0.0


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------


def pipeline_strip(run: pipeline.CachedRun, dark: bool) -> str:
    pal = viz.palette(dark)
    cells = []
    for stage in cfg.STAGE_NAMES:
        done = run.stage_done(stage)
        seconds = run.timings.get(stage)
        glyph = "✓" if done else "○"
        colour = pal.good if done else pal.text_secondary
        timing = f"{seconds:.1f}s" if isinstance(seconds, (int, float)) else "—"
        cells.append(
            f'<div style="flex:1;min-width:110px;padding:10px 12px;'
            f'border:1px solid {pal.grid};border-radius:8px;'
            f'background:transparent">'
            f'<div style="font-size:12px;color:{colour};font-weight:600">'
            f"{glyph} {stage}</div>"
            f'<div style="font-size:18px;color:{pal.text_primary};'
            f'font-variant-numeric:tabular-nums">{timing}</div>'
            f"</div>"
        )
    return (
        '<div style="display:flex;gap:8px;flex-wrap:wrap;margin:4px 0 10px 0">'
        + "".join(cells)
        + "</div>"
    )


def render_header(run: pipeline.CachedRun, dark: bool) -> None:
    st.title("Drug discovery virtual screening")
    st.caption(
        f"EGFR kinase ({cfg.TARGET_PDB_ID}) · fold → generate → filter → dock → rank "
        "· NVIDIA-hosted BioNeMo endpoints"
    )

    if not run.exists:
        st.info(
            "**No run found.** Use **Run screening** in the sidebar for a live "
            "run, or run `python run_pipeline.py` to build a cached run first."
        )
        return

    live = run.mode == "live" and st.session_state.get("just_ran", False)
    if live:
        st.success(f"**Live run** · completed {run.timestamp}")
    else:
        st.info(f"**Cached run {run.timestamp}** · no API calls made to render this")

    st.markdown(pipeline_strip(run, dark), unsafe_allow_html=True)

    total = run.total_time
    # A present-but-null "funnel" key would make .get(...) chain onto None.
    funnel = run.meta.get("funnel") or {}
    columns = st.columns(4)
    columns[0].metric("Total pipeline time", f"{total:.1f}s" if total else "—")
    columns[1].metric("Molecules generated", int(funnel.get("generated", 0) or 0))
    columns[2].metric("Drug-like", int(funnel.get("drug_like", 0) or 0))
    columns[3].metric(
        "Ranked hits", 0 if run.hits is None else len(run.hits)
    )

    errors = run.meta.get("errors") or []
    if isinstance(errors, list) and errors:
        with st.expander(f"{len(errors)} warning(s) from this run"):
            for error in errors:
                st.warning(str(error))


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------


def render_sidebar(settings: Settings) -> Settings:
    st.sidebar.header("Run control")

    key_ok = bool(settings.api_key)
    if key_ok:
        st.sidebar.success("NVIDIA_API_KEY detected")
    else:
        st.sidebar.error(
            "NVIDIA_API_KEY not set. Live runs are disabled; cached runs still work."
        )

    with st.sidebar.expander("Live run settings", expanded=False):
        top_n = st.number_input(
            "Compounds to dock (per receptor)",
            min_value=1, max_value=30, value=settings.dock_top_n,
            help="Hosted endpoints are rate limited; keep this small.",
        )
        num_poses = st.number_input(
            "Poses per compound", min_value=1, max_value=40,
            value=settings.dock_num_poses,
        )
        receptors = st.multiselect(
            "Dock into",
            options=list(cfg.ALL_RECEPTORS),
            default=list(settings.dock_receptors),
            format_func=lambda r: cfg.RECEPTOR_LABELS.get(r, r),
        )
        num_molecules = st.number_input(
            "MolMIM molecules per seed", min_value=1, max_value=100,
            value=settings.molmim_num_molecules,
        )

    chosen_receptors = tuple(receptors) or cfg.ALL_RECEPTORS
    settings = settings.with_overrides(
        dock_top_n=int(top_n),
        dock_num_poses=int(num_poses),
        dock_receptors=chosen_receptors,
        molmim_num_molecules=int(num_molecules),
    )

    st.sidebar.caption(
        f"Live run would make **{settings.expected_dock_calls}** DiffDock calls "
        f"({settings.dock_top_n} compounds x {len(chosen_receptors)} receptor(s))."
    )

    run_clicked = st.sidebar.button(
        "Run screening (live)",
        type="primary",
        disabled=not key_ok,
        width="stretch",
    )
    if st.sidebar.button("Load cached run", width="stretch"):
        st.session_state["just_ran"] = False
        load_run.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("Display")
    viewer_choice = st.sidebar.radio(
        "3D viewer",
        options=[cfg.VIEWER_PY3DMOL, cfg.VIEWER_MOLSTAR],
        index=0 if settings.viewer == cfg.VIEWER_PY3DMOL else 1,
        format_func=lambda v: "py3Dmol" if v == cfg.VIEWER_PY3DMOL else "Mol* (streamlit-molstar)",
        horizontal=False,
    )
    settings = settings.with_overrides(viewer=viewer_choice)

    backend_choice = st.sidebar.radio(
        "Folding backend",
        options=list(cfg.FOLD_BACKENDS),
        index=list(cfg.FOLD_BACKENDS).index(settings.fold_backend),
        format_func=lambda b: cfg.FOLD_BACKEND_LABELS.get(b, b),
        help=(
            "Boltz-2 is the default: it is live, returns mmCIF, and can also "
            "predict binding affinity. Hosted ESMFold was retired on "
            "2026-08-24 (404 for every account). Hosted OpenFold2 currently "
            "faults server-side with a CUDA error on every request, including "
            "in NVIDIA's own playground. ESMFold is kept for a self-hosted NIM."
        ),
    )
    settings = settings.with_overrides(fold_backend=backend_choice)

    st.sidebar.divider()
    st.sidebar.caption(DATA_NOTE)

    if settings.iceberg_configured:
        st.sidebar.caption(
            f"Iceberg sink configured: `{settings.iceberg_table}`"
        )

    if run_clicked:
        execute_live_run(settings)

    return settings


def execute_live_run(settings: Settings) -> None:
    progress_bar = st.sidebar.progress(0.0, text="Starting…")
    log = st.sidebar.empty()
    stage_order = {name: i for i, name in enumerate(cfg.STAGE_NAMES)}

    def progress(stage: str, fraction: float, message: str) -> None:
        base = stage_order.get(stage, 0) / len(cfg.STAGE_NAMES)
        span = 1 / len(cfg.STAGE_NAMES)
        overall = min(max(base + fraction * span, 0.0), 1.0)
        progress_bar.progress(overall, text=f"{stage}: {message}")
        log.caption(f"{stage} · {message}")

    try:
        report = pipeline.run_pipeline(settings, progress=progress)
    except Exception as exc:
        progress_bar.empty()
        st.sidebar.error(f"{type(exc).__name__}: {exc}")
        return

    progress_bar.progress(1.0, text="Done")
    st.session_state["just_ran"] = True
    st.session_state["last_timings"] = report.timings
    load_run.clear()
    st.sidebar.success(
        f"Live run finished in {report.timings.get('total', 0):.1f}s"
    )
    st.rerun()


# --------------------------------------------------------------------------
# Tab 1: Fold
# --------------------------------------------------------------------------


def sequence_folder(settings: Settings, dark: bool) -> None:
    """Fold an arbitrary sequence: paste it in, get a structure back.

    Separate from the pipeline on purpose. The pipeline's story is built around
    EGFR and the 1M17 crystal, so a pose-vs-crystal comparison only means
    something for that target. This is the plain tool: sequence in, structure
    out, no claims about anything else.
    """
    max_len, alphabet = settings.fold_limits
    with st.expander("Fold your own sequence", expanded=False):
        st.caption(
            f"{cfg.FOLD_BACKEND_LABELS.get(settings.fold_backend, settings.fold_backend)}"
            f" · up to {max_len} residues · sent to NVIDIA-hosted endpoints"
        )
        raw = st.text_area(
            "Amino acid sequence",
            key="own_sequence",
            height=120,
            placeholder="MRPSGTAGAALLALLAALCPASRA…",
            help="One-letter codes. Whitespace and FASTA headers are stripped.",
        )
        go = st.button("Fold sequence", disabled=not settings.api_key)
        if not settings.api_key:
            st.caption("Set NVIDIA_API_KEY to enable live folding.")

        if go:
            try:
                cleaned = client.validate_sequence(raw, settings.fold_backend)
            except ValueError as exc:
                st.error(str(exc))
                return
            with st.spinner(f"Folding {len(cleaned)} residues…"):
                try:
                    result = client.fold(cleaned, settings)
                except Exception as exc:
                    st.error(f"{type(exc).__name__}: {exc}")
                    return
            st.session_state["own_fold"] = {
                "structure": result.pdb,
                "format": result.structure_format,
                "confidences": result.per_residue_confidence,
                "mean": result.mean_confidence,
                "reported": result.reported_confidence,
                "length": len(cleaned),
                "elapsed": result.elapsed_s,
                "backend": settings.fold_backend,
            }

        folded = st.session_state.get("own_fold")
        if not folded:
            return

        columns = st.columns(4)
        columns[0].metric("Residues", folded["length"])
        columns[1].metric("Mean confidence", f"{folded['mean']:.1f}")
        columns[2].metric(
            "Model confidence",
            f"{folded['reported']:.2f}" if folded["reported"] is not None else "n/a",
        )
        columns[3].metric("Time", f"{folded['elapsed']:.1f}s")
        if not folded["confidences"]:
            st.warning(
                "No per-residue confidence was found in the returned "
                f"{folded['format']}, so the cartoon is not confidence-coloured."
            )
        show_structure(
            settings,
            viz.view_structure_confidence(
                folded["structure"], folded["confidences"], dark=dark
            ),
            molstar_pdb=folded["structure"],
        )
        st.download_button(
            "Download structure",
            data=folded["structure"],
            file_name=f"folded.{'cif' if folded['format'] in ('mmcif', 'cif') else 'pdb'}",
            mime="text/plain",
        )


def tab_fold(run: pipeline.CachedRun, settings: Settings, dark: bool, viewer: str) -> None:
    st.subheader("1 · Fold the target")
    backend = str(run.meta.get("params", {}).get("fold_backend") or settings.fold_backend)
    st.caption(
        f"Hosted **{cfg.FOLD_BACKEND_LABELS.get(backend, backend)}** predicts "
        "the EGFR kinase-domain structure from sequence alone. Per-residue "
        "confidence drives the colouring below -- read from the B-factor "
        "column for PDB output, or `B_iso_or_equiv` for mmCIF."
    )

    sequence_folder(settings, dark)

    if not run.esmfold_pdb:
        # ESMFold may be unreachable or the account unentitled. The stage is
        # non-fatal in the pipeline, so show the experimental structure here
        # rather than an empty tab: the rest of the demo is unaffected.
        if run.experimental_pdb:
            st.warning(
                "**No ESMFold prediction in this run.** Showing the "
                f"experimental {cfg.TARGET_PDB_ID} structure instead, coloured "
                "by crystallographic B-factor (which measures atomic "
                "displacement, **not** prediction confidence). See the run "
                "warnings above for why folding was skipped."
            )
            experimental = su.atom_records_only(run.experimental_pdb, cfg.TARGET_CHAIN)
            values = su.bfactors(experimental)
            columns = st.columns(3)
            columns[0].metric("Source", f"RCSB {cfg.TARGET_PDB_ID}")
            columns[1].metric("Residues", len(values))
            columns[2].metric(
                "Mean B-factor",
                f"{sum(values) / len(values):.1f}" if values else "—",
            )
            show_structure(
                viz.view_structure_confidence(experimental, values, dark=dark),
                height=520,
                molstar_pdb=experimental,
                viewer=viewer,
            )
        else:
            st.info(
                "No predicted structure cached yet. Run the pipeline to "
                "populate this tab."
            )
        return

    confidences = su.bfactors(run.esmfold_pdb)
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    low, high = viz.confidence_scale(confidences)

    columns = st.columns(4)
    columns[0].metric("Sequence length", f"{int(run.meta.get('sequence_length', 0) or len(confidences))} aa")
    columns[1].metric(
        "Mean confidence",
        f"{mean_conf:.2f}" if high <= 1.5 else f"{mean_conf:.1f}",
        help=f"Mean B-factor across CA atoms, on an inferred 0–{high:g} scale.",
    )
    columns[2].metric("ESMFold call time", f"{run.timings.get('Fold', 0):.1f}s")
    columns[3].metric("Residues scored", len(confidences))

    overlay = st.toggle(
        f"Overlay the experimental {cfg.TARGET_PDB_ID} structure",
        value=False,
        help="Superimposes on CA atoms (sequence-aligned) and reports the RMSD.",
    )

    st.markdown(viz.confidence_legend_html(dark), unsafe_allow_html=True)

    if overlay and run.experimental_pdb:
        try:
            experimental = su.atom_records_only(run.experimental_pdb, cfg.TARGET_CHAIN)
            transform = su.ca_superimpose(
                run.experimental_pdb, run.esmfold_pdb, cfg.TARGET_CHAIN, None
            )
            moved = su.transform_pdb(run.esmfold_pdb, transform)
            left, right = st.columns([3, 1])
            with left:
                show_structure(
                    viz.view_overlay(moved, experimental, dark=dark),
                    height=520, molstar_pdb=None, viewer=cfg.VIEWER_PY3DMOL,
                )
            with right:
                st.metric("CA RMSD", f"{transform.rmsd:.2f} Å")
                st.caption(f"{transform.n_atoms} CA atoms paired by sequence alignment.")
                st.markdown(
                    f'<span style="color:{viz.palette(dark).series[0]}">■</span> ESMFold '
                    f'prediction<br><span style="color:{viz.palette(dark).crystal}">■</span> '
                    f"Experimental {cfg.TARGET_PDB_ID}",
                    unsafe_allow_html=True,
                )
        except ValueError as exc:
            st.warning(f"Could not superimpose: {exc}")
    else:
        show_structure(
            viz.view_structure_confidence(run.esmfold_pdb, confidences, dark=dark),
            height=520,
            molstar_pdb=run.esmfold_pdb,
            viewer=viewer,
        )

    with st.expander("Download the predicted structure"):
        st.download_button(
            "esmfold.pdb",
            run.esmfold_pdb,
            file_name="esmfold.pdb",
            mime="chemical/x-pdb",
        )


# --------------------------------------------------------------------------
# Tab 2: Generate
# --------------------------------------------------------------------------


def tab_generate(run: pipeline.CachedRun, dark: bool) -> None:
    st.subheader("2 · Generate analogs")
    st.caption(
        "Hosted **MolMIM** explores chemical space around each seed drug with "
        "CMA-ES, optimising QED. Atoms that differ from the seed are highlighted."
    )

    generated = run.generated
    filtered = run.filtered
    if generated is None or generated.empty:
        st.info("No generated molecules cached yet.")
        return

    # DataFrame.get returns a scalar default when the column is absent, and
    # indexing with that scalar would raise, so branch on the column instead.
    analogs = (
        generated[generated["source"] == "molmim"]
        if "source" in generated.columns
        else generated
    )
    seeds_present = sorted(
        s for s in generated["seed_name"].dropna().unique() if s in cfg.SEED_SMILES
    )
    if not seeds_present:
        st.warning("No seed attribution found in the cached generated molecules.")
        return

    seed_name = st.radio("Seed", seeds_present, horizontal=True)
    seed_smiles = cfg.SEED_SMILES[seed_name]

    # Rank this seed's analogs by QED where we have it, else by MolMIM score.
    subset = analogs[analogs["seed_name"] == seed_name].copy()
    if filtered is not None and not filtered.empty:
        qed_map = filtered.set_index("smiles")["qed"].to_dict()
        sim_map = filtered.set_index("smiles")["similarity_to_seed"].to_dict()
        subset["_canonical"] = subset["smiles"].map(
            lambda s: cf.canonical_smiles(str(s)) or ""
        )
        subset["qed"] = subset["_canonical"].map(qed_map)
        subset["similarity"] = subset["_canonical"].map(sim_map)
        subset = subset.sort_values("qed", ascending=False, na_position="last")
    else:
        subset["qed"] = None
        subset["similarity"] = None

    top = subset.head(4)

    st.markdown("**Seed vs top analogs** — orange atoms differ from the seed")
    panels = st.columns(1 + len(top))
    with panels[0]:
        st.markdown(
            f"<div style='text-align:center;font-weight:600;font-size:13px'>"
            f"{seed_name} (seed)</div>",
            unsafe_allow_html=True,
        )
        st.image(
            f"data:image/svg+xml;base64,{_b64(viz.mol_to_svg(seed_smiles, dark=dark))}",
            width="stretch",
        )
        seed_qed = cf.describe(seed_smiles)
        st.caption(
            f"QED {seed_qed['qed']:.3f} · similarity 1.000" if seed_qed else "—"
        )

    for column, (_, row) in zip(panels[1:], top.iterrows()):
        smiles = str(row["smiles"])
        with column:
            st.markdown(
                "<div style='text-align:center;font-weight:600;font-size:13px'>"
                "analog</div>",
                unsafe_allow_html=True,
            )
            highlight = viz.mcs_highlight_atoms(seed_smiles, smiles)
            st.image(
                f"data:image/svg+xml;base64,"
                f"{_b64(viz.mol_to_svg(smiles, highlight_atoms=highlight, dark=dark))}",
                width="stretch",
            )
            qed = row.get("qed")
            similarity = row.get("similarity")
            bits = []
            if pd.notna(qed):
                bits.append(f"QED {float(qed):.3f}")
            if pd.notna(similarity):
                bits.append(f"similarity {float(similarity):.3f}")
            bits.append(f"{len(highlight)} atoms differ")
            st.caption(" · ".join(bits))

    st.divider()
    left, right = st.columns(2)
    with left:
        st.markdown("**MolMIM score distribution**")
        scores = pd.to_numeric(analogs.get("score"), errors="coerce").dropna()
        if scores.empty:
            st.caption(
                "The cached MolMIM response carried no per-molecule score, so "
                "there is nothing to plot here."
            )
        else:
            st.plotly_chart(
                viz.score_histogram(scores.tolist(), dark=dark),
                width="stretch",
            )
    with right:
        st.markdown("**Similarity to seed vs QED**")
        if filtered is None or filtered.empty:
            st.caption("Needs the filtered table; run the Filter stage.")
        else:
            st.plotly_chart(
                viz.similarity_qed_scatter(filtered, dark=dark),
                width="stretch",
            )

    with st.expander(f"All {len(analogs)} generated molecules"):
        st.dataframe(
            analogs[[c for c in ("seed_name", "smiles", "score") if c in analogs.columns]],
            width="stretch",
            hide_index=True,
        )


def _b64(text: str) -> str:
    import base64

    return base64.b64encode(text.encode("utf-8")).decode("ascii")


# --------------------------------------------------------------------------
# Tab 3: Filter
# --------------------------------------------------------------------------


def lipinski_table_html(df: pd.DataFrame, dark: bool, limit: int = 12) -> str:
    """Detail table: thumbnail plus a green/red glyph per Lipinski rule."""
    pal = viz.palette(dark)
    head = (
        f'<tr style="text-align:left;color:{pal.text_secondary};font-size:12px">'
        '<th style="padding:6px 10px">Structure</th>'
        '<th style="padding:6px 10px">MW</th>'
        '<th style="padding:6px 10px">LogP</th>'
        '<th style="padding:6px 10px">HBD</th>'
        '<th style="padding:6px 10px">HBA</th>'
        '<th style="padding:6px 10px">TPSA</th>'
        '<th style="padding:6px 10px">QED</th>'
        '<th style="padding:6px 10px">Rule of five</th>'
        "</tr>"
    )

    rows = []
    for _, row in df.head(limit).iterrows():
        svg = viz.mol_to_svg(str(row["smiles"]), width=120, height=90, dark=dark)
        chips = " ".join(
            viz.pass_fail_html(bool(row[column]), label.split(" ")[0], dark)
            for (_, _, label), column in zip(cf.LIPINSKI_RULES, cf.PASS_COLUMNS)
            if column in row
        )
        badge = ""
        if bool(row.get("is_seed")):
            badge = (
                f'<div style="font-size:11px;color:{pal.series[0]};font-weight:600">'
                f'★ {html_lib.escape(str(row.get("seed_name") or "seed"))}</div>'
            )
        rows.append(
            f'<tr style="border-top:1px solid {pal.grid};color:{pal.text_primary};'
            f'font-size:13px;font-variant-numeric:tabular-nums">'
            f'<td style="padding:6px 10px">{svg}{badge}</td>'
            f'<td style="padding:6px 10px">{float(row["mw"]):.1f}</td>'
            f'<td style="padding:6px 10px">{float(row["logp"]):.2f}</td>'
            f'<td style="padding:6px 10px">{int(row["hbd"])}</td>'
            f'<td style="padding:6px 10px">{int(row["hba"])}</td>'
            f'<td style="padding:6px 10px">{float(row["tpsa"]):.1f}</td>'
            f'<td style="padding:6px 10px">{float(row["qed"]):.3f}</td>'
            f'<td style="padding:6px 10px">{chips}</td>'
            f"</tr>"
        )

    return (
        '<div style="overflow-x:auto"><table style="width:100%;border-collapse:collapse">'
        + head + "".join(rows) + "</table></div>"
    )


def tab_filter(run: pipeline.CachedRun, settings: Settings, dark: bool) -> None:
    st.subheader("3 · Filter for drug-likeness")
    st.caption(
        "**RDKit** computes MW, LogP, HBD, HBA, TPSA and QED, deduplicates by "
        f"canonical SMILES, and keeps molecules with at most "
        f"{settings.max_lipinski_violations} Lipinski violation(s)."
    )

    filtered = run.filtered
    if filtered is None or filtered.empty:
        st.info("No filtered molecules cached yet.")
        return

    left, right = st.columns([2, 3])
    with left:
        st.markdown("**Attrition funnel**")
        stages = run.funnel_counts
        if stages and any(count for _, count in stages):
            st.plotly_chart(viz.funnel_chart(stages, dark=dark), width="stretch")
        else:
            st.caption("No funnel counts recorded for this run.")
    with right:
        st.markdown("**Chemical space vs the rule of five**")
        st.plotly_chart(viz.mw_logp_scatter(filtered, dark=dark), width="stretch")

    st.divider()
    st.markdown(f"**Drug-like molecules** — showing the top 12 of {len(filtered)} by QED")
    st.markdown(lipinski_table_html(filtered, dark), unsafe_allow_html=True)

    with st.expander(f"Full sortable table ({len(filtered)} molecules)"):
        columns = [
            c for c in (
                "smiles", "seed_name", "is_seed", "mw", "logp", "hbd", "hba",
                "tpsa", "qed", "lipinski_violations", "similarity_to_seed",
            ) if c in filtered.columns
        ]
        st.dataframe(
            filtered[columns], width="stretch", hide_index=True,
            column_config={
                "qed": st.column_config.NumberColumn("QED", format="%.3f"),
                "mw": st.column_config.NumberColumn("MW", format="%.1f"),
                "logp": st.column_config.NumberColumn("LogP", format="%.2f"),
                "similarity_to_seed": st.column_config.NumberColumn(
                    "Similarity", format="%.3f"
                ),
            },
        )


# --------------------------------------------------------------------------
# Tab 4: Dock
# --------------------------------------------------------------------------


def tab_dock(run: pipeline.CachedRun, dark: bool) -> None:
    st.subheader("4 · Dock into the target")
    st.caption(
        "Hosted **DiffDock** places each compound in the binding site. "
        + POSE_QUALITY_NOTE
    )

    hits = run.hits
    if hits is None or hits.empty:
        st.info("No docking results cached yet.")
        return

    receptors = [r for r in hits["receptor"].dropna().unique()]
    columns = st.columns([1, 2, 1])
    with columns[0]:
        receptor = st.selectbox(
            "Receptor",
            receptors,
            format_func=lambda r: cfg.RECEPTOR_LABELS.get(r, r),
        )
    subset = hits[hits["receptor"] == receptor].reset_index(drop=True)

    with columns[1]:
        def _label(index: int) -> str:
            row = subset.iloc[index]
            name = row.get("seed_name") or "analog"
            star = " ★seed" if row.get("is_seed") else ""
            confidence = row.get("best_confidence")
            suffix = f" · best {float(confidence):.2f}" if pd.notna(confidence) else ""
            return f"#{int(row['rank'])} {name}{star}{suffix}"

        choice = st.selectbox(
            "Compound", range(len(subset)), format_func=_label
        )
    row = subset.iloc[choice]

    poses = [str(p) for p in as_list(row.get("pose_sdfs"))]
    confidences = [float(c) for c in as_list(row.get("all_confidences"))]
    with columns[2]:
        if poses:
            pose_index = st.selectbox(
                "Pose",
                range(len(poses)),
                format_func=lambda i: (
                    f"Pose {i + 1}"
                    + (f" ({confidences[i]:.3f})" if i < len(confidences) else "")
                ),
            )
        else:
            pose_index = 0

    if not poses:
        st.warning("This result carries no pose geometry.")
        return

    # Prefer the receptor block the run actually sent to DiffDock -- it is
    # pocket-cropped and, for the predicted model, already in the crystal
    # frame, so poses sit in it correctly. Older caches have no such file, so
    # fall back to rebuilding it from the full structure.
    receptor_pdb = run.receptor_pdbs.get(receptor, "")
    if not receptor_pdb.strip():
        receptor_pdb = (
            su.atom_records_only(run.experimental_pdb or "", cfg.TARGET_CHAIN)
            if receptor == cfg.RECEPTOR_EXPERIMENTAL
            else su.atom_records_only(run.esmfold_pdb or "")
        )
    if not receptor_pdb.strip() or "ATOM" not in receptor_pdb:
        st.warning("The receptor structure for this result is not in the cache.")
        return

    receptor_info = (run.meta.get("receptors") or {}).get(receptor)
    if isinstance(receptor_info, dict) and receptor_info.get("cropped"):
        st.caption(
            f"Receptor cropped to the binding site: whole residues within "
            f"{float(receptor_info['radius_a']):.0f} Å of the "
            f"{cfg.CRYSTAL_LIGAND_RESNAME} ligand "
            f"({receptor_info.get('n_residues', '?')} residues). Hosted DiffDock "
            f"takes the receptor inline and rejects the full kinase domain; the "
            f"pocket is also the only part docking uses."
        )

    show_crystal = st.toggle(
        f"Overlay the {cfg.TARGET_PDB_ID} crystal ligand (grey)",
        value=bool(run.crystal_ligand_pdb),
        disabled=not run.crystal_ligand_pdb,
    )

    left, right = st.columns([3, 1])
    with left:
        render_html(
            viz.view_complex(
                receptor_pdb,
                poses[pose_index],
                run.crystal_ligand_pdb if show_crystal else None,
                dark=dark,
            ),
            540,
        )
        st.caption(
            "Protein cartoon · docked pose in sticks · pocket residues within 5 Å "
            "as lines · grey = crystal ligand. View is zoomed to the pose."
        )
    with right:
        best = row.get("best_confidence")
        st.metric(
            "Best pose confidence",
            f"{float(best):.3f}" if pd.notna(best) else "—",
            help="DiffDock pose quality, not binding affinity.",
        )
        st.metric("Poses returned", int(row.get("n_poses") or len(poses)))
        rmsd = row.get("rmsd_to_crystal")
        if pd.notna(rmsd):
            st.metric(
                "RMSD to crystal pose",
                f"{float(rmsd):.2f} Å",
                help=(
                    "Symmetry-aware, measured in place (no re-alignment). "
                    "Under ~2 Å is normally considered a successful redocking."
                ),
            )
            if float(rmsd) <= 2.0:
                st.success("Within the ~2 Å success threshold.")
        elif bool(row.get("is_seed")) and row.get("seed_name") == cfg.CRYSTAL_LIGAND_SEED:
            st.caption("RMSD to the crystal pose could not be computed.")
        else:
            st.caption(
                f"RMSD is only meaningful for {cfg.CRYSTAL_LIGAND_SEED}, which is "
                f"the {cfg.TARGET_PDB_ID} crystal ligand."
            )
        st.download_button(
            "Download pose (SDF)",
            poses[pose_index],
            file_name=f"pose_{receptor}_{int(row['rank'])}_{pose_index + 1}.sdf",
            mime="chemical/x-mdl-sdfile",
        )

    if confidences:
        st.markdown("**Confidence across poses**")
        st.plotly_chart(
            viz.confidence_bar(confidences, dark=dark, selected=pose_index),
            width="stretch",
        )

    if isinstance(receptor_info, dict) and "superposition_rmsd" in receptor_info:
        st.caption(
            f"The predicted model was superimposed onto {cfg.TARGET_PDB_ID} "
            f"before docking (CA RMSD "
            f"{float(receptor_info['superposition_rmsd']):.2f} Å over "
            f"{receptor_info.get('n_aligned_ca', '?')} residues), so poses from "
            f"both receptors are in the same frame and their RMSD numbers are "
            f"directly comparable."
        )


# --------------------------------------------------------------------------
# Tab 5: Shortlist
# --------------------------------------------------------------------------


def tab_shortlist(run: pipeline.CachedRun, settings: Settings, dark: bool) -> None:
    st.subheader("5 · Ranked shortlist")
    st.caption("Ranked by DiffDock pose confidence. " + POSE_QUALITY_NOTE)

    hits = run.hits
    if hits is None or hits.empty:
        st.info("No ranked hits cached yet.")
        return

    display = hits.copy()
    display["structure"] = display["smiles"].map(
        lambda s: viz.mol_to_png_data_uri(str(s), size=120)
    )

    columns = [
        c for c in (
            "structure", "rank", "receptor", "seed_name", "is_seed",
            "best_confidence", "qed", "mw", "logp", "lipinski_violations",
            "rmsd_to_crystal", "n_poses", "smiles",
        ) if c in display.columns
    ]
    st.dataframe(
        display[columns],
        width="stretch",
        hide_index=True,
        column_config={
            "structure": st.column_config.ImageColumn("Structure", width="small"),
            "rank": st.column_config.NumberColumn("#", width="small"),
            "receptor": st.column_config.TextColumn("Receptor"),
            "seed_name": st.column_config.TextColumn("Seed"),
            "is_seed": st.column_config.CheckboxColumn("Is seed"),
            "best_confidence": st.column_config.NumberColumn(
                "Pose quality", format="%.3f",
                help="DiffDock confidence. Not a binding affinity.",
            ),
            "qed": st.column_config.NumberColumn("QED", format="%.3f"),
            "mw": st.column_config.NumberColumn("MW", format="%.1f"),
            "logp": st.column_config.NumberColumn("LogP", format="%.2f"),
            "rmsd_to_crystal": st.column_config.NumberColumn(
                "RMSD to crystal (Å)", format="%.2f"
            ),
        },
    )

    st.markdown("**Pose quality vs drug-likeness**")
    st.plotly_chart(
        viz.shortlist_scatter(hits, dark=dark), width="stretch"
    )

    export = hits.drop(
        columns=[c for c in ("pose_sdfs", "all_confidences") if c in hits.columns]
    )
    buffer = io.StringIO()
    export.to_csv(buffer, index=False)
    left, right = st.columns([1, 3])
    with left:
        st.download_button(
            "Download shortlist (CSV)",
            buffer.getvalue(),
            file_name="bionemo_shortlist.csv",
            mime="text/csv",
            width="stretch",
        )

    with right:
        if not settings.iceberg_configured:
            st.caption(
                "Iceberg write: **not configured** — set `CDW_CONNECTION_NAME` "
                "and `ICEBERG_TABLE` as CAI project environment variables to "
                "enable it."
            )
        else:
            if st.button("Write shortlist to Iceberg"):
                status = iceberg_io.write_hits(hits, settings)
                if status.ok:
                    st.success(status.message)
                elif status.skipped:
                    st.info(status.message)
                else:
                    st.error(status.message)
            else:
                st.caption(
                    f"Iceberg sink ready: `{settings.iceberg_table}` via "
                    f"`{settings.cdw_connection_name}`."
                )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    dark = is_dark()
    settings = Settings.from_env()
    settings = render_sidebar(settings)

    viewer, fallback_note = resolve_viewer(settings.viewer)
    if fallback_note:
        st.sidebar.warning(fallback_note)

    run = load_run(str(settings.results_dir), cache_token(settings.results_dir))

    render_header(run, dark)

    tabs = st.tabs(
        [
            "1 · Fold",
            "2 · Generate",
            "3 · Filter",
            "4 · Dock",
            "5 · Shortlist",
        ]
    )
    with tabs[0]:
        tab_fold(run, settings, dark, viewer)
    with tabs[1]:
        tab_generate(run, dark)
    with tabs[2]:
        tab_filter(run, settings, dark)
    with tabs[3]:
        tab_dock(run, dark)
    with tabs[4]:
        tab_shortlist(run, settings, dark)

    st.divider()
    st.caption(DATA_NOTE)


# Streamlit executes this file as "__main__", so this is the only entrypoint
# needed. It is guarded so that importing app.py (in tests) does not run the UI.
if __name__ == "__main__":
    main()
