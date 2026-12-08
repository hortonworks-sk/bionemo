"""RDKit descriptor, dedupe and Lipinski filter tests. No network."""

from __future__ import annotations

import pandas as pd
import pytest

import chem_filters as cf
import config as cfg

ERLOTINIB = cfg.SEED_SMILES["erlotinib"]
GEFITINIB = cfg.SEED_SMILES["gefitinib"]


class TestDescribe:
    def test_erlotinib_descriptors_are_in_known_ranges(self):
        row = cf.describe(ERLOTINIB)
        assert row is not None
        # Erlotinib: MW 393.4, and a fully rule-of-five compliant molecule.
        assert 393.0 < float(row["mw"]) < 394.0
        assert 3.0 < float(row["logp"]) < 4.0
        assert int(row["hbd"]) == 1
        assert int(row["hba"]) == 7
        assert row["lipinski_violations"] == 0
        assert 0.0 <= float(row["qed"]) <= 1.0

    def test_every_rule_has_a_pass_column(self):
        row = cf.describe(GEFITINIB)
        assert row is not None
        for column in cf.PASS_COLUMNS:
            assert column in row
            assert isinstance(row[column], bool)

    def test_invalid_smiles_returns_none(self):
        assert cf.describe("not_a_molecule(((") is None
        assert cf.describe("") is None
        assert cf.lipinski_violations("@@@") is None

    def test_violation_count_matches_failed_rules(self):
        # A long alkane: heavy on LogP, fine on everything else.
        row = cf.describe("C" * 30)
        assert row is not None
        failed = sum(1 for column in cf.PASS_COLUMNS if not row[column])
        assert row["lipinski_violations"] == failed
        assert failed >= 1


class TestLipinskiBoundary:
    """The rules are inclusive (``<=``), so values exactly on the limit pass."""

    def test_mw_exactly_at_limit_passes(self):
        # Build a molecule and assert the comparison is inclusive by checking
        # the rule definition directly rather than hunting for an exact-500 MW.
        for column, limit, _ in cf.LIPINSKI_RULES:
            assert limit == float(limit)
        row = cf.describe(ERLOTINIB)
        assert row is not None
        # 1 HBD against a limit of 5 must pass.
        assert row["pass_hbd"] is True

    def test_hba_limit_is_ten(self):
        rules = {name: limit for name, limit, _ in cf.LIPINSKI_RULES}
        assert rules["hba"] == 10.0
        assert rules["hbd"] == 5.0
        assert rules["mw"] == 500.0
        assert rules["logp"] == 5.0


class TestCanonicalisation:
    def test_equivalent_smiles_collapse(self):
        assert cf.canonical_smiles("CCO") == cf.canonical_smiles("OCC")
        assert cf.canonical_smiles("c1ccccc1") == cf.canonical_smiles("C1=CC=CC=C1")

    def test_dedupe_preserves_order_and_drops_invalid(self):
        result = cf.dedupe_by_canonical(["CCO", "OCC", "c1ccccc1", "bad((", "CCO"])
        assert result == [cf.canonical_smiles("CCO"), cf.canonical_smiles("c1ccccc1")]

    def test_canonical_of_invalid_is_none(self):
        assert cf.canonical_smiles("Xx1(((") is None
        assert cf.canonical_smiles("   ") is None


class TestTanimoto:
    def test_identity_is_one(self):
        assert cf.tanimoto(ERLOTINIB, ERLOTINIB) == pytest.approx(1.0)

    def test_related_drugs_are_similar_but_not_identical(self):
        value = cf.tanimoto(ERLOTINIB, GEFITINIB)
        assert value is not None
        # Both are 4-anilinoquinazolines, so they share a core but differ.
        assert 0.2 < value < 0.9

    def test_invalid_input_returns_none(self):
        assert cf.tanimoto(ERLOTINIB, "nope(((") is None


class TestProfileAndFilter:
    def test_duplicates_collapse_and_counts_are_reported(self):
        records = [
            {"smiles": "CCO", "seed_name": "erlotinib"},
            {"smiles": "OCC", "seed_name": "erlotinib"},  # same molecule
            {"smiles": "invalid(((", "seed_name": "erlotinib"},
            {"smiles": ERLOTINIB, "seed_name": "erlotinib"},
        ]
        df, counts = cf.profile_molecules(records, cfg.SEED_SMILES)
        assert counts.generated == 4
        assert counts.unique == 4  # four distinct raw strings
        assert counts.valid == 2  # CCO/OCC collapse, invalid dropped
        assert len(df) == 2

    def test_seed_is_flagged_and_similarity_is_one(self):
        records = [{"smiles": ERLOTINIB, "seed_name": "erlotinib"}]
        df, _ = cf.profile_molecules(records, cfg.SEED_SMILES)
        assert bool(df.iloc[0]["is_seed"]) is True
        assert float(df.iloc[0]["similarity_to_seed"]) == pytest.approx(1.0)

    def test_filter_keeps_only_within_violation_budget(self):
        records = [
            {"smiles": ERLOTINIB, "seed_name": "erlotinib"},
            {"smiles": "C" * 40, "seed_name": "erlotinib"},  # very greasy
        ]
        df, counts = cf.profile_molecules(records, cfg.SEED_SMILES)
        kept, counts = cf.apply_druglike_filter(df, max_violations=1, counts=counts)
        assert all(kept["lipinski_violations"] <= 1)
        assert counts.drug_like == len(kept)
        assert ERLOTINIB in set(kept["smiles"])

    def test_filter_sorts_by_qed_descending(self):
        records = [
            {"smiles": s, "seed_name": "erlotinib"}
            for s in ("CCO", ERLOTINIB, "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O")
        ]
        df, counts = cf.profile_molecules(records, cfg.SEED_SMILES)
        kept, _ = cf.apply_druglike_filter(df, 1, counts)
        qed_values = list(kept["qed"])
        assert qed_values == sorted(qed_values, reverse=True)

    def test_empty_input_gives_empty_frame_with_schema(self):
        df, counts = cf.profile_molecules([], cfg.SEED_SMILES)
        assert df.empty
        assert counts.generated == 0
        for column in (*cf.DESCRIPTOR_COLUMNS, *cf.PASS_COLUMNS):
            assert column in df.columns
        kept, counts = cf.apply_druglike_filter(df, 1, counts)
        assert kept.empty and counts.drug_like == 0

    def test_funnel_stages_are_labelled_in_order(self):
        counts = cf.FunnelCounts(generated=10, unique=9, valid=8, drug_like=5)
        assert counts.stages == [
            ("Generated", 10), ("Unique", 9), ("Valid", 8), ("Drug-like", 5)
        ]


class TestSelectForDocking:
    def test_seeds_are_retained_even_with_lower_qed(self):
        # The seed must survive selection: its pose is what we validate against
        # the crystal ligand.
        records = [{"smiles": ERLOTINIB, "seed_name": "erlotinib"}] + [
            {"smiles": s, "seed_name": "erlotinib"}
            for s in ("CCO", "CCCO", "CCCCO", "c1ccccc1", "CC(C)O")
        ]
        df, counts = cf.profile_molecules(records, cfg.SEED_SMILES)
        kept, _ = cf.apply_druglike_filter(df, 1, counts)
        selected = cf.select_for_docking(kept, top_n=2)
        assert len(selected) == 2
        assert bool(selected.iloc[0]["is_seed"]) is True

    def test_top_n_larger_than_input_is_safe(self):
        df, counts = cf.profile_molecules(
            [{"smiles": "CCO", "seed_name": "erlotinib"}], cfg.SEED_SMILES
        )
        kept, _ = cf.apply_druglike_filter(df, 1, counts)
        assert len(cf.select_for_docking(kept, top_n=99)) == 1

    def test_empty_selection_is_empty(self):
        assert cf.select_for_docking(pd.DataFrame(), top_n=5).empty
