"""Every figure and viewer helper for the demo.

Each function returns a value -- a plotly ``Figure``, an SVG string, a data URI
or a block of HTML -- and none of them import or call Streamlit. That keeps them
unit-testable and keeps ``app.py`` about layout.

Colour follows a validated palette (see ``PALETTE``): a fixed categorical order
used at most three slots deep for scatter forms, a single blue hue for ordinal
and sequential magnitude, and a reserved status pair for pass/fail that is
always paired with a glyph and a label so meaning never rests on hue alone. Dark
mode is a selected set of steps from the same ramps, not an automatic inversion.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import Mapping, Sequence

import pandas as pd
import plotly.graph_objects as go
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")


# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Palette:
    surface: str
    text_primary: str
    text_secondary: str
    grid: str
    baseline: str
    #: Categorical slots, in fixed order. Scatter forms use at most three.
    series: tuple[str, ...]
    #: Ordinal blue ramp, light -> dark, within the contrast-safe band.
    ordinal: tuple[str, ...]
    good: str
    critical: str
    neutral_zone: str
    crystal: str

    @property
    def label_on_fill(self) -> str:
        return "#ffffff"


LIGHT = Palette(
    surface="#ffffff",
    text_primary="#191919",
    text_secondary="#666666",
    grid="#e7e7e7",
    baseline="#c2c2c2",
    series=("#257de0", "#f47230", "#00b894"),
    # Ordinal: no lighter than step 250 on a light surface.
    ordinal=("#84b9f3", "#519ced", "#257de0", "#1757ac"),
    good="#0aac23",
    critical="#dc3c3d",
    neutral_zone="rgba(37,125,224,0.08)",
    crystal="#9c9c9c",
)

DARK = Palette(
    surface="#191919",
    text_primary="#efefef",
    text_secondary="#9c9c9c",
    grid="#303030",
    baseline="#474747",
    series=("#338ced", "#e76624", "#00a888"),
    # Ordinal: no darker than step 600 on a dark surface.
    ordinal=("#9dc8f7", "#519ced", "#2370cd", "#1757ac"),
    good="#0aac23",
    critical="#dc3c3d",
    neutral_zone="rgba(51,140,237,0.14)",
    crystal="#9c9c9c",
)


def palette(dark: bool = False) -> Palette:
    return DARK if dark else LIGHT


def _layout(fig: go.Figure, pal: Palette, *, height: int = 340, legend: bool = False) -> go.Figure:
    """Shared chrome: recessive grid and axes, transparent surface, hover on."""
    fig.update_layout(
        height=height,
        margin=dict(l=56, r=24, t=16, b=48),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=pal.text_secondary, size=12),
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0,
            font=dict(color=pal.text_secondary),
        ),
        hoverlabel=dict(font_size=12),
    )
    fig.update_xaxes(
        gridcolor=pal.grid,
        zeroline=False,
        linecolor=pal.baseline,
        tickfont=dict(color=pal.text_secondary),
        title_font=dict(color=pal.text_secondary, size=12),
    )
    fig.update_yaxes(
        gridcolor=pal.grid,
        zeroline=False,
        linecolor=pal.baseline,
        tickfont=dict(color=pal.text_secondary),
        title_font=dict(color=pal.text_secondary, size=12),
    )
    return fig


# --------------------------------------------------------------------------
# 2D molecule drawing
# --------------------------------------------------------------------------


def mcs_highlight_atoms(
    seed_smiles: str, analog_smiles: str, timeout: int = 5
) -> list[int]:
    """Atom indices in ``analog`` that are **not** part of its MCS with the seed.

    These are the atoms that differ from the seed, which is what the Generate tab
    highlights. If no common substructure can be found the whole molecule
    differs, so every atom is returned.
    """
    seed = Chem.MolFromSmiles(seed_smiles)
    analog = Chem.MolFromSmiles(analog_smiles)
    if analog is None:
        return []
    if seed is None:
        return list(range(analog.GetNumAtoms()))

    result = rdFMCS.FindMCS(
        [seed, analog],
        timeout=timeout,
        ringMatchesRingOnly=True,
        completeRingsOnly=False,
    )
    if not result.smartsString:
        return list(range(analog.GetNumAtoms()))

    query = Chem.MolFromSmarts(result.smartsString)
    if query is None:
        return list(range(analog.GetNumAtoms()))
    match = set(analog.GetSubstructMatch(query))
    return [i for i in range(analog.GetNumAtoms()) if i not in match]


def mol_to_svg(
    smiles: str,
    width: int = 260,
    height: int = 200,
    highlight_atoms: Sequence[int] | None = None,
    dark: bool = False,
    highlight_color: tuple[float, float, float] | None = None,
) -> str:
    """2D depiction as an inline SVG, optionally highlighting atoms."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return f'<svg width="{width}" height="{height}"></svg>'

    Chem.rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    options = drawer.drawOptions()
    options.clearBackground = False
    if dark:
        options.setAtomPalette({-1: (0.937, 0.937, 0.937)})

    colour = highlight_color or (0.956, 0.447, 0.188)  # orange, slot 2
    highlights = list(highlight_atoms or [])
    drawer.DrawMolecule(
        mol,
        highlightAtoms=highlights,
        highlightAtomColors={i: colour for i in highlights},
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def mol_to_png_data_uri(smiles: str, size: int = 140) -> str:
    """Base64 PNG data URI, for ``st.column_config.ImageColumn`` thumbnails."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    image = Draw.MolToImage(mol, size=(size, size))
    from io import BytesIO

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------


def score_histogram(
    scores: Sequence[float], dark: bool = False, score_label: str = "MolMIM score"
) -> go.Figure:
    """Distribution of MolMIM scores. Single series, so no legend is needed."""
    pal = palette(dark)
    fig = go.Figure(
        go.Histogram(
            x=list(scores),
            marker=dict(color=pal.series[0], line=dict(width=0)),
            nbinsx=min(max(len(scores) // 2, 6), 24),
            hovertemplate=f"{score_label}: %{{x:.3f}}<br>Count: %{{y}}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.08)
    fig.update_xaxes(title_text=score_label)
    fig.update_yaxes(title_text="Molecules")
    return _layout(fig, pal, height=300)


def similarity_qed_scatter(df: pd.DataFrame, dark: bool = False) -> go.Figure:
    """Similarity-to-seed against QED, one colour per seed.

    At most three categorical slots are used, which is the all-pairs validated
    cap for scatter forms.
    """
    pal = palette(dark)
    fig = go.Figure()
    if df.empty:
        return _layout(fig, pal)

    seeds = [s for s in df["seed_name"].dropna().unique()][:3]
    for index, seed in enumerate(seeds):
        subset = df[df["seed_name"] == seed]
        fig.add_trace(
            go.Scatter(
                x=subset["similarity_to_seed"],
                y=subset["qed"],
                mode="markers",
                name=str(seed),
                marker=dict(
                    size=10,
                    color=pal.series[index % len(pal.series)],
                    line=dict(width=2, color=pal.surface),
                ),
                customdata=subset["smiles"],
                hovertemplate=(
                    "Similarity: %{x:.3f}<br>QED: %{y:.3f}"
                    "<br>%{customdata}<extra>" + str(seed) + "</extra>"
                ),
            )
        )
    fig.update_xaxes(title_text="Tanimoto similarity to seed")
    fig.update_yaxes(title_text="QED (drug-likeness)")
    return _layout(fig, pal, legend=len(seeds) >= 2)


def funnel_chart(stages: Sequence[tuple[str, int]], dark: bool = False) -> go.Figure:
    """Generated -> unique -> valid -> drug-like, as an ordinal blue ramp."""
    pal = palette(dark)
    labels = [name for name, _ in stages]
    values = [value for _, value in stages]
    colours = [pal.ordinal[i % len(pal.ordinal)] for i in range(len(values))]

    fig = go.Figure(
        go.Funnel(
            y=labels,
            x=values,
            marker=dict(color=colours, line=dict(width=2, color=pal.surface)),
            textinfo="value",
            textfont=dict(color=pal.label_on_fill, size=13),
            hovertemplate="%{y}: %{x} molecules<extra></extra>",
        )
    )
    fig.update_layout(margin=dict(l=96, r=24, t=16, b=24))
    return _layout(fig, pal, height=300)


def mw_logp_scatter(
    df: pd.DataFrame,
    dark: bool = False,
    mw_limit: float = 500.0,
    logp_limit: float = 5.0,
) -> go.Figure:
    """MW against LogP with the Lipinski-compliant zone shaded and seeds marked.

    Pass/fail uses the reserved status pair *and* a different marker symbol, so
    the distinction survives colour-vision deficiency and greyscale printing.
    """
    pal = palette(dark)
    fig = go.Figure()
    if df.empty:
        return _layout(fig, pal)

    x_max = max(float(df["mw"].max()) * 1.08, mw_limit * 1.15)
    y_min = min(float(df["logp"].min()) - 0.6, -1.0)
    y_max = max(float(df["logp"].max()) * 1.12, logp_limit * 1.2)

    # The compliant zone, drawn beneath the marks.
    fig.add_shape(
        type="rect",
        x0=0,
        x1=mw_limit,
        y0=y_min,
        y1=logp_limit,
        fillcolor=pal.neutral_zone,
        line=dict(width=0),
        layer="below",
    )
    fig.add_annotation(
        x=mw_limit * 0.03,
        y=logp_limit,
        text="Lipinski zone: MW ≤ 500, LogP ≤ 5",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
        font=dict(color=pal.text_secondary, size=11),
    )

    budget = df["lipinski_violations"] <= 1
    for passed, label, colour, symbol in (
        (True, "≤ 1 violation", pal.good, "circle"),
        (False, "> 1 violation", pal.critical, "x-thin"),
    ):
        subset = df[budget == passed]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["mw"],
                y=subset["logp"],
                mode="markers",
                name=label,
                marker=dict(
                    size=10,
                    color=colour,
                    symbol=symbol,
                    line=dict(
                        width=2,
                        color=pal.surface if passed else colour,
                    ),
                ),
                customdata=subset["smiles"],
                hovertemplate=(
                    "MW: %{x:.1f}<br>LogP: %{y:.2f}"
                    "<br>%{customdata}<extra>" + label + "</extra>"
                ),
            )
        )

    seeds = df[df["is_seed"]] if "is_seed" in df.columns else df.iloc[:0]
    if not seeds.empty:
        fig.add_trace(
            go.Scatter(
                x=seeds["mw"],
                y=seeds["logp"],
                mode="markers+text",
                name="Seed drug",
                marker=dict(
                    size=17,
                    color=pal.series[0],
                    symbol="star",
                    line=dict(width=2, color=pal.surface),
                ),
                text=seeds["seed_name"],
                textposition="top center",
                textfont=dict(color=pal.text_primary, size=11),
                hovertemplate="Seed %{text}<br>MW: %{x:.1f}<br>LogP: %{y:.2f}<extra></extra>",
            )
        )

    fig.update_xaxes(title_text="Molecular weight (Da)", range=[0, x_max])
    fig.update_yaxes(title_text="LogP", range=[y_min, y_max])
    return _layout(fig, pal, legend=True)


def confidence_bar(
    confidences: Sequence[float],
    dark: bool = False,
    selected: int | None = None,
) -> go.Figure:
    """DiffDock confidence across poses.

    Labelled as pose quality, never as binding affinity. The selected pose is
    marked with a ring rather than a different hue, so the bars stay one series.
    """
    pal = palette(dark)
    values = [float(c) for c in confidences]
    labels = [f"Pose {i + 1}" for i in range(len(values))]

    line_widths = [2 if selected == i else 0 for i in range(len(values))]
    line_colours = [pal.text_primary if selected == i else pal.surface for i in range(len(values))]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker=dict(
                color=pal.series[0],
                cornerradius=4,
                line=dict(width=line_widths, color=line_colours),
            ),
            hovertemplate="%{x}<br>Confidence: %{y:.3f}<extra></extra>",
        )
    )
    if values:
        best = max(range(len(values)), key=values.__getitem__)
        fig.add_annotation(
            x=labels[best],
            y=values[best],
            text=f"best {values[best]:.2f}",
            showarrow=False,
            yshift=12,
            font=dict(color=pal.text_primary, size=11),
        )
    fig.update_layout(bargap=0.32)
    fig.update_yaxes(title_text="DiffDock confidence (pose quality)")
    return _layout(fig, pal, height=300)


def shortlist_scatter(
    df: pd.DataFrame,
    dark: bool = False,
    confidence_threshold: float = 0.0,
    qed_threshold: float = 0.5,
    label_top: int = 3,
) -> go.Figure:
    """Docking confidence against QED, with the preferred quadrant marked."""
    pal = palette(dark)
    fig = go.Figure()
    if df.empty:
        return _layout(fig, pal)

    # If DiffDock returned poses but no recognised confidence field, the column
    # arrives all-null with object dtype, which breaks both min/max and
    # nlargest. Coerce and drop the unplottable rows rather than crashing.
    df = df.copy()
    df["best_confidence"] = pd.to_numeric(df["best_confidence"], errors="coerce")
    df["qed"] = pd.to_numeric(df["qed"], errors="coerce")
    df = df.dropna(subset=["best_confidence", "qed"])
    if df.empty:
        fig.add_annotation(
            text="No pose confidences available to plot",
            showarrow=False,
            font=dict(color=pal.text_secondary, size=12),
        )
        return _layout(fig, pal)

    x_min = min(float(df["best_confidence"].min()) - 0.3, confidence_threshold - 0.3)
    x_max = float(df["best_confidence"].max()) + 0.3
    y_min = max(min(float(df["qed"].min()) - 0.05, qed_threshold - 0.05), 0.0)
    y_max = min(float(df["qed"].max()) + 0.05, 1.0)

    fig.add_shape(
        type="rect",
        x0=confidence_threshold,
        x1=x_max,
        y0=qed_threshold,
        y1=y_max,
        fillcolor=pal.neutral_zone,
        line=dict(width=0),
        layer="below",
    )
    fig.add_annotation(
        x=x_max,
        y=y_max,
        text="Preferred: high confidence + high QED",
        showarrow=False,
        xanchor="right",
        yanchor="top",
        font=dict(color=pal.text_secondary, size=11),
    )

    receptors = [r for r in df["receptor"].dropna().unique()][:3]
    for index, receptor in enumerate(receptors):
        subset = df[df["receptor"] == receptor]
        fig.add_trace(
            go.Scatter(
                x=subset["best_confidence"],
                y=subset["qed"],
                mode="markers",
                name=str(receptor),
                marker=dict(
                    size=11,
                    color=pal.series[index % len(pal.series)],
                    line=dict(width=2, color=pal.surface),
                ),
                customdata=subset["smiles"],
                hovertemplate=(
                    "Confidence: %{x:.3f}<br>QED: %{y:.3f}"
                    "<br>%{customdata}<extra>" + str(receptor) + "</extra>"
                ),
            )
        )

    # Selective direct labels: only the top few by confidence.
    top = df.nlargest(min(label_top, len(df)), "best_confidence")
    if not top.empty:
        fig.add_trace(
            go.Scatter(
                x=top["best_confidence"],
                y=top["qed"],
                mode="text",
                text=[f"#{int(r)}" for r in top.get("rank", range(1, len(top) + 1))],
                textposition="top center",
                textfont=dict(color=pal.text_primary, size=11),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_xaxes(title_text="DiffDock confidence (pose quality)", range=[x_min, x_max])
    fig.update_yaxes(title_text="QED (drug-likeness)", range=[y_min, y_max])
    return _layout(fig, pal, legend=len(receptors) >= 2)


def stage_timing_bar(timings: Mapping[str, float], dark: bool = False) -> go.Figure:
    """Per-stage wall-clock time. Single series, ordinal by pipeline order."""
    pal = palette(dark)
    names = list(timings)
    values = [float(timings[name]) for name in names]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=names,
            orientation="h",
            marker=dict(color=pal.series[0], cornerradius=4, line=dict(width=0)),
            hovertemplate="%{y}: %{x:.1f}s<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Seconds")
    fig.update_layout(margin=dict(l=88, r=24, t=8, b=40))
    return _layout(fig, pal, height=200)


# --------------------------------------------------------------------------
# 3D viewers
# --------------------------------------------------------------------------


def _view_html(view) -> str:
    """Extract standalone HTML from a py3Dmol view.

    py3Dmol's API for this differs across releases (3.0.0 is current), so try
    the documented options in order rather than assuming one exists.
    """
    for attempt in ("_make_html", "write_html"):
        method = getattr(view, attempt, None)
        if method is None:
            continue
        try:
            html = method() if attempt == "_make_html" else method(None)
        except TypeError:
            try:
                import io as _io

                buffer = _io.StringIO()
                method(buffer)
                html = buffer.getvalue()
            except Exception:
                continue
        except Exception:
            continue
        if isinstance(html, str) and html.strip():
            return html
    repr_html = getattr(view, "_repr_html_", None)
    if repr_html is not None:
        try:
            return repr_html()
        except Exception:
            pass
    return "<p>Could not render the 3D viewer.</p>"


def confidence_scale(values: Sequence[float]) -> tuple[float, float]:
    """Infer the confidence range for colour mapping.

    pLDDT is reported either 0-1 or 0-100 depending on the producer, and the
    hosted ESMFold scale is not documented, so infer it from the data instead of
    assuming.
    """
    if not values:
        return 0.0, 100.0
    top = max(values)
    return (0.0, 1.0) if top <= 1.5 else (0.0, 100.0)


def model_format(text: str) -> str:
    """3Dmol.js format name for a structure blob.

    3Dmol.js ships first-class parsers for both ``pdb`` and ``cif``, and its
    CIF reader populates ``B_iso_or_equiv`` into the atom's ``b`` field -- the
    same field ``prop: 'b'`` colouring reads. So mmCIF renders and colours
    without any conversion; the format is just an argument.
    """
    head = text.lstrip()[:4096]
    if head.startswith("data_") or "_atom_site." in head:
        return "cif"
    return "pdb"


def view_structure_confidence(
    pdb_text: str,
    confidences: Sequence[float] | None = None,
    width: int = 720,
    height: int = 480,
    dark: bool = False,
) -> str:
    """Cartoon coloured by B-factor, which is per-residue model confidence.

    Accepts PDB records or mmCIF; the format is detected and handed to
    3Dmol.js, which reads both.

    The ``roygb`` gradient runs red -> blue as the value rises, so low-confidence
    regions read warm and confident regions read blue -- the same direction as
    the familiar pLDDT convention.
    """
    import py3Dmol

    low, high = confidence_scale(list(confidences or []))
    pal = palette(dark)
    view = py3Dmol.view(width=width, height=height)
    view.addModel(pdb_text, model_format(pdb_text))
    view.setStyle(
        {
            "cartoon": {
                "colorscheme": {
                    "prop": "b",
                    "gradient": "roygb",
                    "min": low,
                    "max": high,
                }
            }
        }
    )
    view.setBackgroundColor(pal.surface)
    view.zoomTo()
    return _view_html(view)


def view_overlay(
    predicted_pdb: str,
    experimental_pdb: str,
    width: int = 720,
    height: int = 480,
    dark: bool = False,
) -> str:
    """Predicted model over the experimental structure, after superposition.

    The caller is responsible for having already transformed ``predicted_pdb``
    into the experimental frame.
    """
    import py3Dmol

    pal = palette(dark)
    view = py3Dmol.view(width=width, height=height)
    view.addModel(experimental_pdb, model_format(experimental_pdb))
    view.setStyle({"model": 0}, {"cartoon": {"color": pal.crystal, "opacity": 0.65}})
    view.addModel(predicted_pdb, model_format(predicted_pdb))
    view.setStyle({"model": 1}, {"cartoon": {"color": pal.series[0]}})
    view.setBackgroundColor(pal.surface)
    view.zoomTo()
    return _view_html(view)


def view_complex(
    protein_pdb: str,
    pose_sdf: str,
    crystal_ligand_block: str | None = None,
    width: int = 720,
    height: int = 520,
    dark: bool = False,
    pocket_distance: float = 5.0,
) -> str:
    """Protein cartoon, docked pose in sticks, pocket residues as lines.

    Optionally overlays the crystal ligand in grey for visual comparison, and
    zooms to the pose so the view opens on the binding site rather than on the
    whole protein.
    """
    import py3Dmol

    pal = palette(dark)
    view = py3Dmol.view(width=width, height=height)

    # Model 0: receptor.
    view.addModel(protein_pdb, model_format(protein_pdb))
    view.setStyle({"model": 0}, {"cartoon": {"color": "spectrum", "opacity": 0.55}})

    # Model 1: the docked pose.
    view.addModel(pose_sdf, "sdf")
    view.setStyle(
        {"model": 1},
        {"stick": {"colorscheme": "cyanCarbon", "radius": 0.18}},
    )

    # Pocket residues near the pose, added without replacing the cartoon.
    view.addStyle(
        {"model": 0, "within": {"distance": pocket_distance, "sel": {"model": 1}}},
        {"line": {"colorscheme": "grayCarbon"}},
    )
    view.addStyle(
        {"model": 0, "within": {"distance": pocket_distance, "sel": {"model": 1}}},
        {"stick": {"colorscheme": "grayCarbon", "radius": 0.05}},
    )

    # Model 2: the crystal ligand, for reference.
    if crystal_ligand_block and crystal_ligand_block.strip():
        fmt = "sdf" if "$$$$" in crystal_ligand_block or "V2000" in crystal_ligand_block else "pdb"
        view.addModel(crystal_ligand_block, fmt)
        view.setStyle(
            {"model": 2},
            {"stick": {"color": pal.crystal, "radius": 0.10, "opacity": 0.85}},
        )

    view.setBackgroundColor(pal.surface)
    view.zoomTo({"model": 1})
    view.zoom(0.75)
    return _view_html(view)


# --------------------------------------------------------------------------
# Small HTML components
# --------------------------------------------------------------------------

#: Bands matching the ``roygb`` gradient direction used by the fold viewer.
CONFIDENCE_BANDS: tuple[tuple[str, str], ...] = (
    ("#1b64be", "Very high"),
    ("#00b894", "Confident"),
    ("#f2a600", "Low"),
    ("#dc3c3d", "Very low"),
)


def confidence_legend_html(dark: bool = False) -> str:
    """Colour legend for the fold viewer's confidence ramp."""
    pal = palette(dark)
    swatches = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;'
        f'margin-right:16px;font-size:12px;color:{pal.text_secondary}">'
        f'<span style="width:12px;height:12px;border-radius:3px;'
        f'background:{colour};display:inline-block"></span>{label}</span>'
        for colour, label in CONFIDENCE_BANDS
    )
    return (
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;'
        f'padding:6px 0;color:{pal.text_secondary};font-size:12px">'
        f'<span style="margin-right:12px">Per-residue confidence:</span>'
        f"{swatches}</div>"
    )


def pass_fail_html(passed: bool, label: str, dark: bool = False) -> str:
    """Status chip that pairs colour with a glyph and a label, never colour alone."""
    pal = palette(dark)
    colour = pal.good if passed else pal.critical
    glyph = "✓" if passed else "✗"
    return (
        f'<span style="display:inline-flex;align-items:center;gap:4px;'
        f'color:{colour};font-size:12px;font-weight:600">{glyph} {label}</span>'
    )
