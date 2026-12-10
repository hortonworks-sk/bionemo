#!/usr/bin/env python
"""CLI entrypoint for the screening pipeline. Usable as a Cloudera AI Job.

    python run_pipeline.py --generate --dock     # full live run
    python run_pipeline.py --generate            # stop after filtering
    python run_pipeline.py --dock                # reuse cached molecules, dock
    python run_pipeline.py --generate --dock --write-iceberg

With neither flag, both stages run. Every artifact lands in ``results/`` so the
Streamlit app can render the whole demo without making an API call.
"""

from __future__ import annotations

import argparse
import logging
import sys

import config as cfg
import iceberg_io
import pipeline
from config import Settings


def _progress(stage: str, fraction: float, message: str) -> None:
    bar_width = 24
    filled = int(round(fraction * bar_width))
    bar = "#" * filled + "." * (bar_width - filled)
    print(
        f"  {stage:9} [{bar}] {fraction * 100:3.0f}%  {message}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the BioNeMo virtual screening pipeline."
    )
    parser.add_argument(
        "--generate", action="store_true",
        help="Call MolMIM to generate analogs (otherwise reuse the cache).",
    )
    parser.add_argument(
        "--dock", action="store_true",
        help="Call DiffDock on the top compounds.",
    )
    parser.add_argument(
        "--top-n", type=int, default=None,
        help="Override how many compounds to dock (per receptor).",
    )
    parser.add_argument(
        "--receptors", default=None,
        help=f"Comma-separated subset of: {','.join(cfg.ALL_RECEPTORS)}",
    )
    parser.add_argument(
        "--write-iceberg", action="store_true",
        help="Also write the ranked hits to Iceberg (needs CDW_CONNECTION_NAME).",
    )
    parser.add_argument(
        "--target-only", action="store_true",
        help="Fetch just the target structure from RCSB and stop. No API key "
             "needed -- gives the app a real protein to show before any hosted "
             "endpoint is called.",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    if args.target_only:
        run = pipeline.fetch_target_only(Settings.from_env())
        print(
            f"Fetched {cfg.TARGET_PDB_ID} into {Settings.from_env().results_dir}. "
            f"{run.meta['sequence_length']} residues. Open the app to view it."
        )
        return 0

    # With no stage flags, run everything.
    do_generate = args.generate or not (args.generate or args.dock)
    do_dock = args.dock or not (args.generate or args.dock)

    settings = Settings.from_env()
    overrides: dict[str, object] = {}
    if args.top_n is not None:
        overrides["dock_top_n"] = args.top_n
    if args.receptors:
        chosen = tuple(
            r.strip().lower()
            for r in args.receptors.split(",")
            if r.strip().lower() in cfg.ALL_RECEPTORS
        )
        if not chosen:
            parser.error(
                f"--receptors must name at least one of: {','.join(cfg.ALL_RECEPTORS)}"
            )
        overrides["dock_receptors"] = chosen
    if overrides:
        settings = settings.with_overrides(**overrides)

    print()
    print(f"Target        {cfg.TARGET_PDB_ID} chain {cfg.TARGET_CHAIN} (EGFR kinase)")
    print(f"Seeds         {', '.join(sorted(cfg.SEED_SMILES))}")
    print(f"Results dir   {settings.results_dir.resolve()}")
    print(f"Stages        generate={do_generate} dock={do_dock}")
    if do_dock:
        print(
            f"Docking       top {settings.dock_top_n} x "
            f"{len(settings.dock_receptors)} receptor(s) "
            f"= {settings.expected_dock_calls} DiffDock calls"
        )
    print()
    print("Data sent to NVIDIA-hosted endpoints: the public EGFR sequence and")
    print("structure, and public/generated SMILES. Nothing else.")
    print()

    try:
        report = pipeline.run_pipeline(
            settings, do_generate=do_generate, do_dock=do_dock, progress=_progress
        )
    except RuntimeError as exc:
        print(f"\nERROR: {exc}\n", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"\nERROR: {type(exc).__name__}: {exc}\n", file=sys.stderr)
        return 1

    print()
    print("Timings")
    for stage, seconds in report.timings.items():
        print(f"  {stage:9} {seconds:7.1f}s")

    print()
    print(f"Generated     {len(report.generated)} molecules")
    print(f"Drug-like     {len(report.filtered)}")
    print(f"Ranked hits   {len(report.hits)}")

    if not report.hits.empty:
        print()
        print("Top results (DiffDock confidence is pose quality, NOT affinity)")
        columns = [
            c for c in ("rank", "receptor", "seed_name", "qed", "best_confidence",
                        "rmsd_to_crystal")
            if c in report.hits.columns
        ]
        print(report.hits[columns].head(10).to_string(index=False))

    if args.write_iceberg:
        status = iceberg_io.write_hits(report.hits, settings)
        print()
        print(f"Iceberg: {status.message}")

    if report.errors:
        print()
        print("Warnings")
        for error in report.errors:
            print(f"  - {error}")

    print()
    print(f"Cached run written to {settings.results_dir.resolve()}")
    print("Launch the app with:  streamlit run app.py")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
