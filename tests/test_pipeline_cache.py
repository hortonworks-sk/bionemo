"""RunStore caching, stage wiring and the optional Iceberg sink. No network."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import responses

import chem_filters as cf
import config as cfg
import iceberg_io
import pipeline
from config import Settings

SDF_TEXT = """\
ligand
     RDKit          3D

  1  0  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0
M  END
$$$$
"""


# --------------------------------------------------------------------------
# RunStore
# --------------------------------------------------------------------------


class TestRunStore:
    def test_round_trips_every_artifact_type(self, tmp_path: Path):
        store = pipeline.RunStore(tmp_path / "results")
        store.write_text(store.TARGET_PDB, "ATOM  \nEND\n")
        store.write_json(store.TIMINGS, {"Fold": 1.5, "total": 3.0})
        store.write_frame(store.FILTERED, pd.DataFrame({"smiles": ["CCO"], "qed": [0.4]}))

        assert store.read_text(store.TARGET_PDB).startswith("ATOM")
        assert store.read_json(store.TIMINGS)["Fold"] == 1.5
        assert len(store.read_frame(store.FILTERED)) == 1

    def test_missing_artifacts_read_as_none_not_errors(self, tmp_path: Path):
        store = pipeline.RunStore(tmp_path / "nothing-here")
        assert store.read_text(store.TARGET_PDB) is None
        assert store.read_frame(store.HITS) is None
        assert store.read_json(store.META) == {}

    def test_load_of_an_empty_dir_is_a_non_existent_run(self, tmp_path: Path):
        run = pipeline.RunStore(tmp_path / "empty").load()
        assert run.exists is False
        assert run.timestamp is None
        assert run.funnel_counts == []

    def test_parquet_preserves_list_columns(self, tmp_path: Path):
        """Pose SDFs and per-pose confidences are nested columns."""
        store = pipeline.RunStore(tmp_path / "results")
        df = pd.DataFrame(
            {
                "smiles": ["CCO"],
                "pose_sdfs": [[SDF_TEXT, SDF_TEXT]],
                "all_confidences": [[0.1, 0.9]],
            }
        )
        store.write_frame(store.HITS, df)
        restored = store.read_frame(store.HITS)
        assert list(restored.iloc[0]["all_confidences"]) == [0.1, 0.9]
        assert len(restored.iloc[0]["pose_sdfs"]) == 2

    def test_corrupt_json_degrades_to_empty(self, tmp_path: Path):
        store = pipeline.RunStore(tmp_path / "results")
        store.ensure()
        store.path(store.META).write_text("{not json", encoding="utf-8")
        assert store.read_json(store.META) == {}

    def test_raw_response_is_saved_for_schema_diagnosis(self, tmp_path: Path):
        store = pipeline.RunStore(tmp_path / "results")
        target = store.write_raw_response("molmim", {"molecules": "[]"})
        assert target.exists()
        assert json.loads(target.read_text())["molecules"] == "[]"


class TestCachedRun:
    def test_stage_done_and_total_time(self):
        run = pipeline.CachedRun(timings={"Fold": 2.0, "Dock": 30.0, "total": 35.0})
        assert run.stage_done("Fold") is True
        assert run.stage_done("Generate") is False
        assert run.total_time == 35.0

    def test_total_time_is_summed_when_absent(self):
        run = pipeline.CachedRun(timings={"Fold": 2.0, "Dock": 3.0})
        assert run.total_time == 5.0

    def test_funnel_counts_come_from_meta(self):
        run = pipeline.CachedRun(
            meta={"funnel": {"generated": 10, "unique": 9, "valid": 8, "drug_like": 3}}
        )
        assert run.funnel_counts == [
            ("Generated", 10), ("Unique", 9), ("Valid", 8), ("Drug-like", 3)
        ]

    def test_mode_defaults_to_cached(self):
        assert pipeline.CachedRun().mode == "cached"


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------


class TestStageGenerate:
    @responses.activate
    def test_seeds_are_carried_through_alongside_analogs(self, settings):
        responses.post(
            settings.molmim_url,
            json={"molecules": json.dumps([{"sample": "CCO", "score": 0.4}])},
            status=200,
        )
        records, raw_keys = pipeline.stage_generate({"erlotinib": "CCO"}, settings)
        sources = [r["source"] for r in records]
        assert "seed" in sources and "molmim" in sources
        assert raw_keys["erlotinib"]["variant"] == "molecules:json_string"

    @responses.activate
    def test_a_failing_seed_is_recorded_without_aborting_the_stage(self, settings):
        responses.post(settings.molmim_url, status=500, json={})
        records, raw_keys = pipeline.stage_generate({"erlotinib": "CCO"}, settings)
        # The seed itself still survives, so the pipeline can continue.
        assert [r["source"] for r in records] == ["seed"]
        assert "errors" in raw_keys


class TestStageFilter:
    def test_returns_profiled_kept_and_counts(self, settings):
        records = [
            {"smiles": cfg.SEED_SMILES["erlotinib"], "seed_name": "erlotinib"},
            {"smiles": "C" * 40, "seed_name": "erlotinib"},
        ]
        profiled, kept, counts = pipeline.stage_filter(
            records, cfg.SEED_SMILES, settings
        )
        assert len(profiled) == 2
        assert all(kept["lipinski_violations"] <= settings.max_lipinski_violations)
        assert counts.drug_like == len(kept)


class TestStageDock:
    @responses.activate
    def test_docks_each_ligand_into_each_receptor(self, settings, mini_pdb):
        responses.post(
            settings.diffdock_url,
            json={"ligand_positions": [SDF_TEXT], "position_confidence": [0.42]},
            status=200,
        )
        ligands = pd.DataFrame(
            [{"smiles": "CCO", "seed_name": "erlotinib", "qed": 0.4, "is_seed": False}]
        )
        receptors = {"experimental": mini_pdb, "esmfold": mini_pdb}
        rows, raw_keys = pipeline.stage_dock(receptors, ligands, settings)
        assert len(rows) == 2
        assert {r["receptor"] for r in rows} == {"experimental", "esmfold"}
        assert rows[0]["best_confidence"] == 0.42
        assert rows[0]["n_poses"] == 1

    @responses.activate
    def test_a_failed_dock_is_recorded_not_raised(self, settings, mini_pdb):
        responses.post(settings.diffdock_url, status=500, json={})
        ligands = pd.DataFrame(
            [{"smiles": "CCO", "seed_name": "erlotinib", "qed": 0.4, "is_seed": False}]
        )
        rows, raw_keys = pipeline.stage_dock({"experimental": mini_pdb}, ligands, settings)
        assert rows == []
        assert "errors" in raw_keys

    def test_unembeddable_ligand_is_skipped(self, settings, mini_pdb):
        ligands = pd.DataFrame(
            [{"smiles": "bad(((", "seed_name": "x", "qed": 0.1, "is_seed": False}]
        )
        rows, raw_keys = pipeline.stage_dock({"experimental": mini_pdb}, ligands, settings)
        assert rows == []
        assert "errors" in raw_keys

    def test_no_ligands_makes_no_calls(self, settings, mini_pdb):
        rows, _ = pipeline.stage_dock(
            {"experimental": mini_pdb}, pd.DataFrame(columns=["smiles"]), settings
        )
        assert rows == []


class TestFoldFailureIsNonFatal:
    """A dead ESMFold must not cost us stages 2-5.

    ESMFold returned 404 "not found for account" on a key that MolMIM accepted,
    so this is a real operating condition, not a hypothetical. The run has to
    degrade to the experimental receptor rather than abort.
    """

    @responses.activate
    def test_run_completes_without_esmfold(self, settings, mini_pdb, monkeypatch):
        responses.get(
            cfg.RCSB_FASTA_URL.format(pdb_id=cfg.TARGET_PDB_ID),
            body=">1M17_1|Chain A\nMKTG\n",
            status=200,
        )
        responses.get(
            cfg.RCSB_PDB_URL.format(pdb_id=cfg.TARGET_PDB_ID),
            body=mini_pdb,
            status=200,
        )
        # The fold endpoint is dead, exactly as observed live with ESMFold.
        responses.post(
            settings.fold_url,
            json={"status": 404, "title": "Not Found", "detail": "Function ...: Not found for account ..."},
            status=404,
        )
        responses.post(
            settings.molmim_url,
            json={"molecules": json.dumps([{"sample": "CCO", "score": 0.5}])},
            status=200,
        )
        responses.post(
            settings.diffdock_url,
            json={"ligand_positions": [SDF_TEXT], "position_confidence": [0.4]},
            status=200,
        )

        report = pipeline.run_pipeline(
            settings.with_overrides(dock_top_n=1), progress=lambda *a: None
        )

        # The run finished and produced hits despite stage 1 failing.
        assert not report.hits.empty
        assert len(report.filtered) > 0
        assert report.meta["fold_available"] is False
        assert report.meta["mean_confidence"] is None
        assert any("ESMFold unavailable" in e for e in report.errors)
        # Only the experimental receptor was used.
        assert set(report.hits["receptor"]) == {cfg.RECEPTOR_EXPERIMENTAL}
        # No predicted structure was cached, but the experimental one was.
        store = pipeline.RunStore(settings.results_dir)
        assert store.read_text(store.ESMFOLD_PDB) is None
        assert store.read_text(store.TARGET_PDB) is not None

    @responses.activate
    def test_no_receptor_at_all_is_a_clear_error(self, settings, mini_pdb):
        responses.get(
            cfg.RCSB_FASTA_URL.format(pdb_id=cfg.TARGET_PDB_ID),
            body=">x\nMKTG\n", status=200,
        )
        responses.get(
            cfg.RCSB_PDB_URL.format(pdb_id=cfg.TARGET_PDB_ID),
            body=mini_pdb, status=200,
        )
        responses.post(settings.fold_url, json={}, status=404)
        responses.post(
            settings.molmim_url, json={"generated": ["CCO"]}, status=200
        )
        # Asking for only the esmfold receptor, which the failure removed.
        with pytest.raises(RuntimeError, match="No receptor is available"):
            pipeline.run_pipeline(
                settings.with_overrides(
                    dock_receptors=(cfg.RECEPTOR_ESMFOLD,), dock_top_n=1
                ),
                progress=lambda *a: None,
            )


class TestStageRank:
    def test_sorts_by_confidence_and_numbers_from_one(self):
        rows = [
            {"smiles": "A", "best_confidence": 0.1},
            {"smiles": "B", "best_confidence": 0.9},
            {"smiles": "C", "best_confidence": 0.5},
        ]
        ranked = pipeline.stage_rank(rows)
        assert list(ranked["smiles"]) == ["B", "C", "A"]
        assert list(ranked["rank"]) == [1, 2, 3]

    def test_missing_confidences_sort_last(self):
        rows = [
            {"smiles": "A", "best_confidence": None},
            {"smiles": "B", "best_confidence": 0.3},
        ]
        ranked = pipeline.stage_rank(rows)
        assert list(ranked["smiles"]) == ["B", "A"]

    def test_empty_input_has_the_full_schema(self):
        ranked = pipeline.stage_rank([])
        assert ranked.empty
        for column in ("rank", "best_confidence", "pose_sdfs", "rmsd_to_crystal"):
            assert column in ranked.columns


# --------------------------------------------------------------------------
# Iceberg sink
# --------------------------------------------------------------------------


class TestIcebergSink:
    def test_skips_cleanly_when_not_configured(self, settings):
        status = iceberg_io.write_hits(
            pd.DataFrame({"rank": [1], "smiles": ["CCO"]}), settings
        )
        assert status.skipped is True
        assert status.ok is False
        assert "CDW_CONNECTION_NAME" in status.message

    def test_skips_when_cml_is_unavailable(self, settings):
        """Off-platform, the cml import fails and we report rather than raise."""
        configured = settings.with_overrides(cdw_connection_name="demo-dwh")
        status = iceberg_io.write_hits(
            pd.DataFrame({"rank": [1], "smiles": ["CCO"]}), configured
        )
        assert status.ok is False
        assert status.attempted is False
        assert "cml.data_v1" in status.message

    def test_skips_on_empty_hits(self, settings):
        configured = settings.with_overrides(cdw_connection_name="demo-dwh")
        status = iceberg_io.write_hits(pd.DataFrame(), configured)
        assert status.skipped is True
        assert "No ranked hits" in status.message

    def test_nested_columns_are_dropped_and_counted(self):
        df = pd.DataFrame(
            {
                "rank": [1],
                "smiles": ["CCO"],
                "pose_sdfs": [[SDF_TEXT, SDF_TEXT]],
                "all_confidences": [[0.1, 0.9]],
            }
        )
        flat = iceberg_io.table_frame(df)
        assert "pose_sdfs" not in flat.columns
        assert "all_confidences" not in flat.columns
        assert flat.iloc[0]["n_poses_kept"] == 2


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------


class TestSettings:
    def test_urls_are_assembled_from_base_and_paths(self):
        s = Settings(base_url="https://x/v1/biology/", esmfold_path="/nvidia/esmfold")
        assert s.esmfold_url == "https://x/v1/biology/nvidia/esmfold"

    def test_default_paths_match_the_verified_hosted_paths(self):
        s = Settings()
        assert s.esmfold_path == "nvidia/esmfold"
        assert s.molmim_path == "nvidia/molmim/generate"
        assert s.diffdock_path == "mit/diffdock"

    def test_expected_dock_calls_multiplies_by_receptors(self):
        s = Settings(dock_top_n=6, dock_receptors=("experimental", "esmfold"))
        assert s.expected_dock_calls == 12

    def test_public_params_never_include_the_api_key(self):
        params = Settings(api_key="super-secret").public_params()
        assert "super-secret" not in json.dumps(params)

    def test_env_overrides_are_read(self, monkeypatch):
        monkeypatch.setenv("DOCK_TOP_N", "3")
        monkeypatch.setenv("DOCK_RECEPTORS", "experimental")
        monkeypatch.setenv("VIEWER", "molstar")
        s = Settings.from_env()
        assert s.dock_top_n == 3
        assert s.dock_receptors == ("experimental",)
        assert s.viewer == "molstar"

    def test_bad_env_values_fall_back_to_defaults(self, monkeypatch):
        monkeypatch.setenv("DOCK_TOP_N", "not-a-number")
        monkeypatch.setenv("VIEWER", "nonsense")
        monkeypatch.setenv("DOCK_RECEPTORS", "bogus")
        s = Settings.from_env()
        assert s.dock_top_n == Settings.dock_top_n
        assert s.viewer == "py3dmol"
        assert s.dock_receptors == cfg.ALL_RECEPTORS

    def test_with_overrides_keeps_immutability(self):
        s = Settings(dock_top_n=6)
        assert s.with_overrides(dock_top_n=2).dock_top_n == 2
        assert s.dock_top_n == 6
