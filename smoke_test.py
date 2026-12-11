#!/usr/bin/env python
"""Validate an NVIDIA_API_KEY against all three hosted BioNeMo endpoints.

Run this before a demo. It makes the smallest useful call to each endpoint and
prints pass/fail per endpoint, so a key, quota or endpoint-path problem shows up
in about a minute rather than in front of an audience.

    python smoke_test.py
    python smoke_test.py --dump-raw      # also save raw JSON for schema checks
    python smoke_test.py --only esmfold

``--dump-raw`` matters: two of the three hosted response schemas are not
documented (see bionemo_client). Saving the raw responses is how we replace the
defensive parsers with verified ones.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import bionemo_client as client
import config as cfg
import structure_utils as su
from config import Settings

#: A short peptide, deliberately tiny so the fold call is quick and cheap.
TINY_SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"

#: Caffeine, the molecule NVIDIA's own MolMIM examples use.
TINY_SMILES = "CN1C=NC2=C1C(=O)N(C(=O)N2C)C"

PASS = "PASS"
FAIL = "FAIL"


def _line(name: str, status: str, detail: str, elapsed: float | None = None) -> str:
    timing = f"  [{elapsed:5.1f}s]" if elapsed is not None else "  [    -]"
    return f"  {status:4}  {name:10}{timing}  {detail}"


def _dump(path: Path, name: str, payload: object) -> None:
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"{name}.json"
    target.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print(f"        raw response -> {target}")


def check_fold(settings: Settings, dump_dir: Path | None) -> bool:
    """Check whichever folding backend is configured.

    Defaults to Boltz-2. Hosted ESMFold was retired on 2026-08-24 (404), and
    hosted OpenFold2 currently faults server-side with a CUDA error on every
    request, including in NVIDIA's own playground.
    """
    name = settings.fold_backend
    # Folding is the slow one and the connection is held open while the job
    # runs, so without this the script looks hung for minutes.
    print(
        f"        folding {len(TINY_SEQUENCE)} residues; the service holds the "
        f"connection open, so this can take up to "
        f"{settings.http_timeout:.0f}s...",
        flush=True,
    )
    try:
        result = client.fold(TINY_SEQUENCE, settings)
        if dump_dir:
            _dump(dump_dir, f"fold_{name}", {
                "note": "parsed result; re-run with the raw dump below for the full body",
                "pdb_first_200": result.pdb[:200],
                "raw_keys": result.raw_keys,
            })
        mean = result.mean_confidence
        extra = (
            f", reported confidence {result.reported_confidence:.3f}"
            if result.reported_confidence is not None else ""
        )
        print(
            _line(
                name, PASS,
                f"{len(result.per_residue_confidence)} residues, "
                f"{result.structure_format} output, mean confidence "
                f"{mean:.1f}{extra}, shape "
                f"{result.raw_keys.get('fold_variant') or result.raw_keys.get('variant')!r}"
                + (
                    f", affinities for {sorted(result.affinities)}"
                    if result.affinities else ""
                ),
                result.elapsed_s,
            )
        )
        return True
    except Exception as exc:
        print(_line(name, FAIL, f"{type(exc).__name__}: {exc}"))
        if "404" in str(exc) and name == cfg.FOLD_ESMFOLD:
            print("        Hosted ESMFold was retired on 2026-08-24. Use the")
            print("        default backend instead: unset FOLD_BACKEND.")
        elif "CUDA" in str(exc) and name == cfg.FOLD_OPENFOLD2:
            print("        This is a GPU fault inside NVIDIA's deployment, not")
            print("        a problem with the request -- their own playground")
            print("        fails the same way. Use FOLD_BACKEND=boltz2.")
        return False


def check_molmim(settings: Settings, dump_dir: Path | None) -> bool:
    name = "molmim"
    # Built by the same function the pipeline uses, so a parameter combination
    # that the real run would reject cannot pass here. Only the sizes are
    # reduced, to keep the check cheap.
    body = client.molmim_payload(
        TINY_SMILES,
        settings.with_overrides(
            molmim_num_molecules=3, molmim_particles=8, molmim_iterations=2
        ),
    )
    try:
        payload, elapsed = client.invoke(settings.molmim_url, body, settings)
        if dump_dir:
            _dump(dump_dir, name, payload)
        molecules, score_type, raw_keys = client.parse_molmim_response(payload)
        print(
            _line(
                name, PASS,
                f"{len(molecules)} molecules, score_type {score_type!r}, "
                f"response shape {raw_keys.get('variant')!r}",
                elapsed,
            )
        )
        return True
    except Exception as exc:
        print(_line(name, FAIL, f"{type(exc).__name__}: {exc}"))
        return False


def check_diffdock(
    settings: Settings, dump_dir: Path | None, max_residues: int | None = None
) -> bool:
    name = "diffdock"
    pdb_path = Path(settings.data_dir) / f"{cfg.TARGET_PDB_ID}.pdb"
    try:
        if pdb_path.exists():
            protein = su.atom_records_only(
                pdb_path.read_text(encoding="utf-8"), cfg.TARGET_CHAIN
            )
        else:
            import pipeline

            protein = su.atom_records_only(
                pipeline.fetch_target_pdb(cfg.TARGET_PDB_ID), cfg.TARGET_CHAIN
            )
        ligand = su.smiles_to_sdf(TINY_SMILES)

        if max_residues:
            protein = su.truncate_to_residues(protein, max_residues)
            how = f"first {max_residues} residues"
        else:
            # The real path: crop to the binding pocket so the body fits.
            raw = (
                pdb_path.read_text(encoding="utf-8")
                if pdb_path.exists()
                else protein
            )
            ref = su.coords_from_block(
                su.extract_hetatm(raw, cfg.CRYSTAL_LIGAND_RESNAME, cfg.TARGET_CHAIN)
            )
            if ref.size:
                crop = su.fit_receptor_to_budget(
                    raw,
                    ref,
                    overhead_bytes=len(ligand) + 1024,
                    max_bytes=settings.dock_max_request_bytes,
                    radii=settings.dock_pocket_radii,
                    chain=cfg.TARGET_CHAIN,
                )
                protein = crop.pdb
                how = (
                    f"{crop.radius:.0f} A pocket, {crop.n_residues} residues"
                    if crop.cropped
                    else f"full chain, {crop.n_residues} residues"
                )
            else:
                how = "full chain (no crystal ligand to centre a pocket on)"

        print(
            f"        protein {protein.count(chr(10))} ATOM lines "
            f"({how}), request ~{(len(protein) + len(ligand)) // 1024} KiB"
        )

        body = {
            "protein": protein,
            "ligand": ligand,
            "ligand_file_type": "sdf",
            "num_poses": 1,
            "time_divisions": 20,
            "steps": 18,
            "save_trajectory": False,
            "is_staged": False,
        }
        payload, elapsed = client.invoke(settings.diffdock_url, body, settings)
        if dump_dir:
            _dump(dump_dir, name, payload)
        poses, confidences, status, raw_keys = client.parse_diffdock_response(payload)
        print(
            _line(
                name, PASS,
                f"{len(poses)} pose(s), {len(confidences)} confidence(s), "
                f"status {status!r}, fields "
                f"{raw_keys.get('pose_variant')!r}/{raw_keys.get('confidence_variant')!r}",
                elapsed,
            )
        )
        return True
    except Exception as exc:
        print(_line(name, FAIL, f"{type(exc).__name__}: {exc}"))
        return False


#: Ordered cheapest-first, so a key or quota problem shows up before the slow
#: docking call rather than after it.
CHECKS = ("molmim", "fold", "diffdock")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate NVIDIA_API_KEY against the hosted BioNeMo endpoints."
    )
    parser.add_argument(
        "--only",
        choices=CHECKS,
        action="append",
        help="Check only this endpoint (repeatable).",
    )
    parser.add_argument(
        "--small-protein",
        type=int,
        metavar="N",
        help=(
            "Send only the first N residues to DiffDock. Use this to tell a "
            "rejected-payload error apart from a wrong request schema: if 60 "
            "residues succeed where the full receptor 500s, the limit is size."
        ),
    )
    parser.add_argument(
        "--dump-raw",
        action="store_true",
        help="Save each raw JSON response under results/raw/ for schema checks.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Log HTTP retries and response bodies as they happen.",
    )
    args = parser.parse_args(argv)

    # Retry warnings reach stderr via logging's last-resort handler even without
    # this; -v adds INFO (202 polling, redirects) and a readable format.
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="  %(levelname)-7s %(message)s",
    )

    settings = Settings.from_env()

    print()
    print("BioNeMo hosted endpoint smoke test")
    print("-" * 72)
    try:
        settings.require_api_key()
    except RuntimeError as exc:
        print(f"  {FAIL}  {exc}")
        return 2
    print(f"  key:  set ({len(settings.api_key or '')} chars, value never printed)")
    print(f"  base: {settings.base_url}")
    print(f"  fold: {settings.fold_backend} -> {settings.fold_url}")
    print("-" * 72)

    dump_dir = settings.results_dir / "raw" if args.dump_raw else None
    selected = args.only or list(CHECKS)

    started = time.monotonic()
    results: dict[str, bool] = {}
    for name in selected:
        if name == "diffdock":
            results[name] = check_diffdock(settings, dump_dir, args.small_protein)
        elif name == "fold":
            results[name] = check_fold(settings, dump_dir)
        else:
            results[name] = check_molmim(settings, dump_dir)
    elapsed = time.monotonic() - started

    print("-" * 72)
    passed = sum(1 for ok in results.values() if ok)
    print(f"  {passed}/{len(results)} endpoints reachable in {elapsed:.1f}s")
    failed = [name for name, ok in results.items() if not ok]
    if failed:
        print(f"  failing: {', '.join(failed)}")
        print()
        print("  Common causes: key not entitled to that model, free-tier credits")
        print("  exhausted, or the endpoint path moved. Override a path with the")
        print("  ESMFOLD_PATH / MOLMIM_PATH / DIFFDOCK_PATH env vars.")
        if "diffdock" in failed:
            print()
            print("  DiffDock sends the whole receptor inline, so a repeatable 5xx")
            print("  often means the request body was too large. Re-run with")
            print("  `--small-protein 60`: if that passes, the schema is right and")
            print("  the full receptor is over the limit.")
    print()
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
