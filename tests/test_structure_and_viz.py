"""Structure handling and visual helper tests. No network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from rdkit import Chem

import chem_filters as cf
import config as cfg
import structure_utils as su
import viz
from conftest import MINI_PDB

ERLOTINIB = cfg.SEED_SMILES["erlotinib"]
GEFITINIB = cfg.SEED_SMILES["gefitinib"]


# --------------------------------------------------------------------------
# PDB record surgery
# --------------------------------------------------------------------------


class TestAtomRecords:
    def test_hetatm_is_removed(self, mini_pdb):
        result = su.atom_records_only(mini_pdb)
        assert "HETATM" not in result
        assert "HOH" not in result
        assert result.count("ATOM") == 16

    def test_chain_filter(self, mini_pdb):
        assert "ATOM" in su.atom_records_only(mini_pdb, chain="A")
        assert su.atom_records_only(mini_pdb, chain="Z").strip() == "END"

    def test_output_is_terminated(self, mini_pdb):
        assert su.atom_records_only(mini_pdb).rstrip().endswith("END")


class TestExtractHetatm:
    def test_extracts_named_group_only(self, mini_pdb):
        block = su.extract_hetatm(mini_pdb, "LIG")
        lines = [l for l in block.splitlines() if l.startswith("HETATM")]
        assert len(lines) == 2
        assert all("LIG" in line for line in lines)

    def test_is_case_insensitive(self, mini_pdb):
        assert su.extract_hetatm(mini_pdb, "lig") == su.extract_hetatm(mini_pdb, "LIG")

    def test_missing_group_returns_empty(self, mini_pdb):
        assert su.extract_hetatm(mini_pdb, "XYZ") == ""


class TestTruncateToResidues:
    def test_keeps_the_requested_number_of_residues(self, mini_pdb):
        result = su.truncate_to_residues(su.atom_records_only(mini_pdb), 2)
        residues = {line[21:27] for line in result.splitlines() if line.startswith("ATOM")}
        assert len(residues) == 2

    def test_keeps_whole_residues_not_partial(self, mini_pdb):
        """Cutting mid-residue would hand DiffDock a broken receptor."""
        result = su.truncate_to_residues(su.atom_records_only(mini_pdb), 2)
        # MET and LYS have 4 atoms each in the fixture.
        assert len([l for l in result.splitlines() if l.startswith("ATOM")]) == 8

    def test_shrinks_the_payload(self, mini_pdb):
        full = su.atom_records_only(mini_pdb)
        assert len(su.truncate_to_residues(full, 1)) < len(full)

    def test_asking_for_more_than_exists_returns_everything(self, mini_pdb):
        full = su.atom_records_only(mini_pdb)
        truncated = su.truncate_to_residues(full, 999)
        assert truncated.count("ATOM") == full.count("ATOM")

    def test_output_is_still_parseable_as_a_structure(self, mini_pdb):
        result = su.truncate_to_residues(su.atom_records_only(mini_pdb), 3)
        assert su.bfactors(result) == [85.50, 70.25, 42.00]


class TestBfactors:
    def test_ca_only_by_default(self, mini_pdb):
        assert su.bfactors(mini_pdb) == [85.50, 70.25, 42.00, 55.00]

    def test_mean_matches_manual_average(self, mini_pdb):
        values = su.bfactors(mini_pdb)
        assert su.mean_bfactor(mini_pdb) == pytest.approx(sum(values) / len(values))

    def test_mean_of_empty_is_zero(self):
        assert su.mean_bfactor("END\n") == 0.0


class TestSequenceFromFasta:
    def test_joins_wrapped_lines(self):
        fasta = ">1M17_1|Chain A|x|y\nMKTAY\nIAKQR\n"
        assert su.sequence_from_fasta(fasta) == "MKTAYIAKQR"

    def test_stops_at_the_second_record(self):
        fasta = ">a\nMKT\n>b\nZZZ\n"
        assert su.sequence_from_fasta(fasta) == "MKT"


# --------------------------------------------------------------------------
# Superposition
# --------------------------------------------------------------------------


class TestSuperposition:
    def test_self_superposition_is_identity(self, mini_pdb):
        result = su.ca_superimpose(mini_pdb, mini_pdb)
        assert result.rmsd == pytest.approx(0.0, abs=1e-6)
        assert result.n_atoms == 4
        assert np.allclose(result.rotation, np.eye(3), atol=1e-6)

    def test_translated_copy_recovers_zero_rmsd(self, mini_pdb):
        """A rigid translation must superimpose perfectly."""
        shifted = su.transform_pdb(
            mini_pdb,
            su.Superposition(
                rotation=np.eye(3),
                translation=np.array([5.0, -3.0, 2.0]),
                rmsd=0.0,
                n_atoms=0,
            ),
        )
        result = su.ca_superimpose(mini_pdb, shifted)
        assert result.rmsd == pytest.approx(0.0, abs=1e-4)

    def test_transform_round_trip_restores_coordinates(self, mini_pdb):
        forward = su.Superposition(
            rotation=np.eye(3), translation=np.array([1.0, 2.0, 3.0]),
            rmsd=0.0, n_atoms=0,
        )
        moved = su.transform_pdb(mini_pdb, forward)
        back = su.transform_pdb(
            moved,
            su.Superposition(
                rotation=np.eye(3), translation=np.array([-1.0, -2.0, -3.0]),
                rmsd=0.0, n_atoms=0,
            ),
        )
        assert su.bfactors(back) == su.bfactors(mini_pdb)

        def coords(pdb: str) -> list[list[float]]:
            return [
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                for line in pdb.splitlines()
                if line.startswith("ATOM")
            ]

        for before, after in zip(coords(mini_pdb), coords(back)):
            assert after == pytest.approx(before, abs=1e-3)

    def test_too_few_atoms_raises(self):
        tiny = (
            "ATOM      1  CA  MET A   1       0.000   0.000   0.000  1.00 50.00\n"
            "END\n"
        )
        with pytest.raises(ValueError, match="at least 3|No standard"):
            su.ca_superimpose(tiny, tiny)

    def test_no_residues_raises(self):
        with pytest.raises(ValueError, match="No standard"):
            su.ca_superimpose("END\n", "END\n")

    def test_apply_uses_biopython_convention(self):
        transform = su.Superposition(
            rotation=np.eye(3), translation=np.array([1.0, 1.0, 1.0]),
            rmsd=0.0, n_atoms=0,
        )
        assert np.allclose(transform.apply(np.array([[0.0, 0.0, 0.0]])), [[1, 1, 1]])


# --------------------------------------------------------------------------
# Ligand geometry and RMSD
# --------------------------------------------------------------------------


class TestLigandGeometry:
    def test_smiles_to_sdf_produces_3d_coordinates(self):
        sdf = su.smiles_to_sdf("CCO")
        mol = Chem.MolFromMolBlock(sdf)
        assert mol is not None
        assert mol.GetNumConformers() == 1
        coords = mol.GetConformer().GetPositions()
        # A real 3D embedding is not all in one plane.
        assert np.ptp(coords[:, 2]) > 1e-6

    def test_smiles_to_sdf_is_deterministic(self):
        assert su.smiles_to_sdf("CCO") == su.smiles_to_sdf("CCO")

    def test_invalid_smiles_raises(self):
        with pytest.raises(ValueError, match="Could not parse"):
            su.smiles_to_sdf("not_a_molecule(((")

    def test_centroid_of_sdf(self):
        sdf = su.smiles_to_sdf("CCO")
        centroid = su.sdf_centroid(sdf)
        assert centroid is not None and len(centroid) == 3


class TestPoseRmsd:
    """RMSD must be measured in place, never after re-aligning."""

    def test_identical_pose_scores_zero(self):
        sdf = su.smiles_to_sdf("CCO")
        reference = Chem.MolFromMolBlock(sdf, removeHs=True)
        assert su.pose_rmsd(sdf, reference) == pytest.approx(0.0, abs=1e-6)

    def test_translated_pose_scores_the_translation(self):
        """A 10 A displacement must report ~10 A, not ~0.

        This is the regression guard for using GetBestRMS (which would
        superimpose first and wrongly report ~0) instead of CalcRMS.
        """
        sdf = su.smiles_to_sdf("CCO")
        reference = Chem.MolFromMolBlock(sdf, removeHs=True)
        moved_sdf = su.transform_sdf(
            sdf,
            su.Superposition(
                rotation=np.eye(3), translation=np.array([10.0, 0.0, 0.0]),
                rmsd=0.0, n_atoms=0,
            ),
        )
        value = su.pose_rmsd(moved_sdf, reference)
        assert value == pytest.approx(10.0, abs=0.01)

    def test_mismatched_molecules_return_none(self):
        reference = Chem.MolFromMolBlock(su.smiles_to_sdf("CCO"), removeHs=True)
        assert su.pose_rmsd(su.smiles_to_sdf("c1ccccc1"), reference) is None

    def test_garbage_input_returns_none(self):
        reference = Chem.MolFromMolBlock(su.smiles_to_sdf("CCO"), removeHs=True)
        assert su.pose_rmsd("not an sdf", reference) is None

    def test_ligand_from_pdb_block_applies_bond_orders(self):
        """A PDB block carries no bond orders; the template restores them."""
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        from rdkit.Chem import AllChem

        AllChem.EmbedMolecule(mol, randomSeed=1)
        pdb_block = Chem.MolToPDBBlock(mol)
        rebuilt = su.ligand_from_pdb_block(pdb_block, "CCO")
        assert rebuilt is not None
        assert rebuilt.GetNumAtoms() == 3  # heavy atoms only

    def test_empty_block_returns_none(self):
        assert su.ligand_from_pdb_block("", "CCO") is None

    def test_pose_rmsd_to_crystal_wrapper(self):
        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        from rdkit.Chem import AllChem

        AllChem.EmbedMolecule(mol, randomSeed=1)
        pdb_block = Chem.MolToPDBBlock(mol)
        sdf = Chem.MolToMolBlock(Chem.RemoveHs(mol))
        value = su.pose_rmsd_to_crystal(sdf, pdb_block, "CCO")
        assert value == pytest.approx(0.0, abs=1e-3)


# --------------------------------------------------------------------------
# MCS highlighting
# --------------------------------------------------------------------------


class TestMcsHighlight:
    def test_identical_molecules_have_no_differing_atoms(self):
        assert viz.mcs_highlight_atoms(ERLOTINIB, ERLOTINIB) == []

    def test_related_drugs_differ_in_some_but_not_all_atoms(self):
        differing = viz.mcs_highlight_atoms(ERLOTINIB, GEFITINIB)
        total = Chem.MolFromSmiles(GEFITINIB).GetNumAtoms()
        assert 0 < len(differing) < total

    def test_returned_indices_are_valid_atom_indices(self):
        differing = viz.mcs_highlight_atoms(ERLOTINIB, GEFITINIB)
        total = Chem.MolFromSmiles(GEFITINIB).GetNumAtoms()
        assert all(0 <= i < total for i in differing)
        assert len(set(differing)) == len(differing)

    def test_substituent_addition_highlights_only_the_new_atoms(self):
        """Toluene vs benzene: exactly the added methyl carbon differs."""
        differing = viz.mcs_highlight_atoms("c1ccccc1", "Cc1ccccc1")
        assert len(differing) == 1
        mol = Chem.MolFromSmiles("Cc1ccccc1")
        assert mol.GetAtomWithIdx(differing[0]).GetSymbol() == "C"
        assert not mol.GetAtomWithIdx(differing[0]).GetIsAromatic()

    def test_unrelated_molecules_highlight_everything_or_nearly(self):
        differing = viz.mcs_highlight_atoms("CCO", "c1ccc2ccccc2c1")
        total = Chem.MolFromSmiles("c1ccc2ccccc2c1").GetNumAtoms()
        assert len(differing) >= total - 2

    def test_invalid_analog_returns_empty(self):
        assert viz.mcs_highlight_atoms(ERLOTINIB, "bad(((") == []

    def test_invalid_seed_highlights_whole_analog(self):
        differing = viz.mcs_highlight_atoms("bad(((", "CCO")
        assert len(differing) == Chem.MolFromSmiles("CCO").GetNumAtoms()


# --------------------------------------------------------------------------
# Figures and small components
# --------------------------------------------------------------------------


@pytest.fixture
def sample_frame() -> pd.DataFrame:
    records = [
        {"smiles": ERLOTINIB, "seed_name": "erlotinib", "score": 0.6},
        {"smiles": GEFITINIB, "seed_name": "gefitinib", "score": 0.5},
        {"smiles": "CCOc1ccccc1", "seed_name": "erlotinib", "score": 0.3},
        {"smiles": "C" * 40, "seed_name": "erlotinib", "score": 0.1},
    ]
    df, counts = cf.profile_molecules(records, cfg.SEED_SMILES)
    return df


class TestFigures:
    @pytest.mark.parametrize("dark", [False, True])
    def test_every_chart_builds_in_both_modes(self, sample_frame, dark):
        assert viz.score_histogram([0.1, 0.4, 0.5], dark=dark).data
        assert viz.similarity_qed_scatter(sample_frame, dark=dark) is not None
        assert viz.funnel_chart(
            [("Generated", 10), ("Unique", 8), ("Valid", 7), ("Drug-like", 4)],
            dark=dark,
        ).data
        assert viz.mw_logp_scatter(sample_frame, dark=dark) is not None
        assert viz.confidence_bar([0.2, 0.9], dark=dark, selected=1).data
        assert viz.stage_timing_bar({"Fold": 2.0, "Dock": 30.0}, dark=dark).data

    def test_charts_handle_empty_frames(self):
        empty = pd.DataFrame(
            columns=["similarity_to_seed", "qed", "seed_name", "smiles", "mw", "logp",
                     "lipinski_violations", "is_seed", "receptor", "best_confidence"]
        )
        assert viz.similarity_qed_scatter(empty) is not None
        assert viz.mw_logp_scatter(empty) is not None
        assert viz.shortlist_scatter(empty) is not None
        assert viz.confidence_bar([]) is not None

    def test_shortlist_scatter_marks_receptors(self):
        df = pd.DataFrame(
            {
                "best_confidence": [0.5, -0.2],
                "qed": [0.7, 0.4],
                "smiles": ["CCO", "CC"],
                "receptor": ["experimental", "esmfold"],
                "rank": [1, 2],
            }
        )
        figure = viz.shortlist_scatter(df)
        names = {trace.name for trace in figure.data if trace.name}
        assert {"experimental", "esmfold"} <= names

    def test_shortlist_scatter_survives_all_null_confidences(self):
        """DiffDock may return poses with no recognised confidence field.

        That makes the column all-null with object dtype, which breaks min/max
        and nlargest; the chart must degrade to a message instead of raising.
        """
        df = pd.DataFrame(
            {
                "best_confidence": [None, None],
                "qed": [0.4, 0.5],
                "smiles": ["CCO", "CC"],
                "receptor": ["experimental", "esmfold"],
                "rank": [1, 2],
            }
        )
        figure = viz.shortlist_scatter(df)
        assert figure is not None
        assert figure.layout.annotations  # explains why it is empty

    def test_shortlist_scatter_plots_the_rows_that_do_have_confidence(self):
        df = pd.DataFrame(
            {
                "best_confidence": [0.5, None],
                "qed": [0.7, 0.4],
                "smiles": ["CCO", "CC"],
                "receptor": ["experimental", "experimental"],
                "rank": [1, 2],
            }
        )
        figure = viz.shortlist_scatter(df)
        plotted = sum(
            len(trace.x) for trace in figure.data if trace.mode == "markers"
        )
        assert plotted == 1

    def test_mw_logp_scatter_draws_the_lipinski_zone(self, sample_frame):
        figure = viz.mw_logp_scatter(sample_frame)
        assert figure.layout.shapes
        assert figure.layout.shapes[0].x1 == 500.0


class TestPalette:
    def test_light_and_dark_differ_and_are_complete(self):
        light, dark = viz.palette(False), viz.palette(True)
        assert light.surface != dark.surface
        assert light.series != dark.series
        # Scatter forms use at most three slots, the all-pairs validated cap.
        assert len(light.series) == 3 and len(dark.series) == 3

    def test_ordinal_ramp_is_contrast_safe_length(self):
        assert len(viz.palette(False).ordinal) == 4


class TestDrawing:
    def test_svg_is_produced_and_highlight_is_accepted(self):
        svg = viz.mol_to_svg(ERLOTINIB, highlight_atoms=[0, 1, 2])
        assert "<svg" in svg and "</svg>" in svg

    def test_svg_for_invalid_smiles_is_a_blank_placeholder(self):
        assert "<svg" in viz.mol_to_svg("bad(((")

    def test_png_data_uri(self):
        uri = viz.mol_to_png_data_uri(ERLOTINIB)
        assert uri.startswith("data:image/png;base64,")
        assert len(uri) > 200

    def test_png_for_invalid_smiles_is_empty(self):
        assert viz.mol_to_png_data_uri("bad(((") == ""


class TestConfidenceScale:
    def test_fraction_scale_is_detected(self):
        assert viz.confidence_scale([0.3, 0.95]) == (0.0, 1.0)

    def test_percent_scale_is_detected(self):
        assert viz.confidence_scale([30.0, 95.0]) == (0.0, 100.0)

    def test_empty_defaults_to_percent(self):
        assert viz.confidence_scale([]) == (0.0, 100.0)


class TestHtmlComponents:
    def test_legend_lists_every_band(self):
        html = viz.confidence_legend_html()
        for _, label in viz.CONFIDENCE_BANDS:
            assert label in html

    def test_pass_fail_pairs_colour_with_a_glyph_and_label(self):
        """Meaning must never rest on colour alone."""
        passed = viz.pass_fail_html(True, "MW")
        failed = viz.pass_fail_html(False, "MW")
        assert "✓" in passed and "MW" in passed
        assert "✗" in failed and "MW" in failed
        assert passed != failed

    def test_viewers_render_html(self, mini_pdb):
        structure = su.atom_records_only(mini_pdb)
        assert "<div" in viz.view_structure_confidence(structure, [85.0, 70.0])
        assert "<div" in viz.view_overlay(structure, structure)
        assert "<div" in viz.view_complex(structure, su.smiles_to_sdf("CCO"))


class TestCoordsFromBlock:
    def test_reads_atom_and_hetatm_coordinates(self):
        coords = su.coords_from_block(MINI_PDB)
        assert coords.shape == (19, 3)
        assert coords[0].tolist() == [10.0, 10.0, 10.0]

    def test_ignores_non_coordinate_records(self):
        assert su.coords_from_block("REMARK nothing here\nEND\n").shape == (0, 3)

    def test_skips_malformed_coordinate_fields(self):
        broken = "ATOM      1  N   MET A   1      ??????  10.000  10.000\n"
        assert su.coords_from_block(broken).shape == (0, 3)


class TestExtractPocket:
    #: Closest approach from the LIG HETATM to each residue, measured:
    #: GLY 4 12.58 A, THR 3 13.04 A, LYS 2 15.84 A, MET 1 17.49 A. So a radius
    #: sweep brings them in one at a time, which is what these tests lean on.
    def _residues(self, block):
        return sorted(
            {line[17:27].strip() for line in block.splitlines() if line.startswith("ATOM")}
        )

    def test_keeps_only_residues_in_range(self):
        ref = su.coords_from_block(su.extract_hetatm(MINI_PDB, "LIG", "A"))
        near = su.extract_pocket(MINI_PDB, ref, radius=13.0, chain="A")
        far = su.extract_pocket(MINI_PDB, ref, radius=30.0, chain="A")
        assert self._residues(near) == ["GLY A   4"]
        assert len(self._residues(far)) == 4

    def test_keeps_residues_whole(self):
        # GLY 4's CA is the closest atom to the ligand; a residue in range must
        # contribute every one of its atoms, not just the ones within radius.
        ref = su.coords_from_block(su.extract_hetatm(MINI_PDB, "LIG", "A"))
        block = su.extract_pocket(MINI_PDB, ref, radius=13.0, chain="A")
        gly = [l for l in block.splitlines() if l[17:27].strip().startswith("GLY")]
        assert len(gly) == 4

    def test_drops_hetatm_so_the_crop_is_a_clean_receptor(self):
        ref = su.coords_from_block(su.extract_hetatm(MINI_PDB, "LIG", "A"))
        block = su.extract_pocket(MINI_PDB, ref, radius=30.0, chain="A")
        assert "HETATM" not in block
        assert "HOH" not in block

    def test_empty_reference_is_rejected(self):
        with pytest.raises(ValueError, match="reference coordinates"):
            su.extract_pocket(MINI_PDB, np.empty((0, 3)), radius=10.0)

    def test_nothing_in_range_is_an_error_not_an_empty_receptor(self):
        far_away = np.array([[500.0, 500.0, 500.0]])
        with pytest.raises(ValueError, match="No residues found"):
            su.extract_pocket(MINI_PDB, far_away, radius=5.0)


class TestFitReceptorToBudget:
    def _ref(self):
        return su.coords_from_block(su.extract_hetatm(MINI_PDB, "LIG", "A"))

    def test_small_receptor_is_sent_whole(self):
        crop = su.fit_receptor_to_budget(MINI_PDB, self._ref(), max_bytes=100_000)
        assert crop.cropped is False
        assert crop.radius == float("inf")
        assert crop.n_residues == 4
        assert "HETATM" not in crop.pdb

    def test_overhead_counts_towards_the_budget(self):
        whole = su.atom_records_only(MINI_PDB, "A")
        # Just big enough for the receptor alone, but not with the ligand too.
        crop = su.fit_receptor_to_budget(
            MINI_PDB, self._ref(), overhead_bytes=500, max_bytes=len(whole) + 100,
            radii=(30.0, 13.0),
        )
        assert crop.cropped is True
        assert crop.request_bytes <= len(whole) + 100

    def test_picks_the_largest_radius_that_fits(self):
        wide = su.extract_pocket(MINI_PDB, self._ref(), 30.0, "A")
        budget = len(wide) - 10
        crop = su.fit_receptor_to_budget(
            MINI_PDB, self._ref(), max_bytes=budget, radii=(30.0, 16.0, 13.0),
        )
        assert crop.cropped is True
        assert crop.radius == 16.0
        assert crop.request_bytes <= budget

    def test_reported_size_matches_the_block_it_returns(self):
        crop = su.fit_receptor_to_budget(
            MINI_PDB, self._ref(), overhead_bytes=64, max_bytes=100_000
        )
        assert crop.request_bytes == len(crop.pdb) + 64

    def test_impossible_budget_raises_rather_than_sending_a_doomed_request(self):
        with pytest.raises(ValueError, match="Could not crop"):
            su.fit_receptor_to_budget(
                MINI_PDB, self._ref(), max_bytes=10, radii=(30.0, 13.0)
            )


#: Realistically shaped mmCIF, as a folding model would emit it.
MINI_CIF = """data_prediction_1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 N N MET A 1 10.000 10.000 10.000 1.00 70.10
ATOM 2 C CA MET A 1 11.000 10.000 10.000 1.00 88.50
ATOM 3 C C MET A 1 12.000 10.000 10.000 1.00 70.10
ATOM 4 C CA LYS A 2 13.500 12.000 10.000 1.00 92.20
ATOM 5 C CA THR A 3 12.200 15.100 13.400 1.00 42.00
ATOM 6 C CA GLY A 4 16.800 13.400 11.900 1.00 55.00
HETATM 7 O O HOH A 5 20.000 20.000 20.000 1.00 30.00
#
"""


class TestFormatSniffing:
    def test_mmcif_is_detected_from_its_own_markers(self):
        assert su.is_mmcif(MINI_CIF) is True

    def test_pdb_is_not_mistaken_for_mmcif(self):
        assert su.is_mmcif(MINI_PDB) is False

    def test_viz_maps_formats_to_3dmol_names(self):
        # 3Dmol.js calls it "cif", not "mmcif".
        assert viz.model_format(MINI_CIF) == "cif"
        assert viz.model_format(MINI_PDB) == "pdb"


class TestMmcifToPdb:
    """mmCIF is converted only where DiffDock forces PDB on us."""

    def test_pdb_input_passes_through_untouched(self):
        assert su.to_pdb(MINI_PDB) == MINI_PDB

    def test_atom_site_loop_becomes_fixed_width_records(self):
        out = su.to_pdb(MINI_CIF)
        lines = [l for l in out.splitlines() if l.startswith(("ATOM", "HETATM"))]
        assert len(lines) == 7
        # Element-aligned atom names: " CA ", never "CA  ".
        assert lines[1][12:16] == " CA "
        # Coordinates land in the columns Bio.PDB and 3Dmol.js expect.
        assert lines[1][30:38].strip() == "11.000"
        assert lines[1][60:66].strip() == "88.50"
        assert lines[1][21:22] == "A"

    def test_record_type_is_preserved(self):
        out = su.to_pdb(MINI_CIF)
        assert any(l.startswith("HETATM") and "HOH" in l for l in out.splitlines())

    def test_bfactors_survive_the_conversion(self):
        assert su.bfactors(su.to_pdb(MINI_CIF)) == [88.5, 92.2, 42.0, 55.0]

    def test_converted_structure_is_parseable_for_superposition(self):
        out = su.to_pdb(MINI_CIF)
        result = su.ca_superimpose(out, out)
        assert result.rmsd == pytest.approx(0.0, abs=1e-6)

    def test_superposition_accepts_mmcif_directly(self):
        # _parse sniffs the format, so callers need not convert first.
        result = su.ca_superimpose(MINI_CIF, MINI_CIF)
        assert result.n_atoms == 4

    def test_a_multi_character_chain_id_is_refused_not_truncated(self):
        # PDB cannot express it; silently writing "L" for "LONG" would
        # corrupt the receptor rather than fail.
        bad = MINI_CIF.replace(" A 1 10.000", " LONG 1 10.000")
        with pytest.raises(ValueError, match="one character"):
            su.to_pdb(bad)

    def test_missing_required_columns_is_a_clear_error(self):
        stripped = "data_x\nloop_\n_atom_site.id\n_atom_site.Cartn_x\n1 1.0\n#\n"
        with pytest.raises(ValueError, match="missing columns"):
            su.to_pdb(stripped)

    def test_no_rows_is_an_error_rather_than_an_empty_receptor(self):
        with pytest.raises(ValueError, match="no readable _atom_site rows"):
            su.to_pdb("data_x\nloop_\n_atom_site.label_atom_id\n#\n")

    def test_dot_and_question_placeholders_are_treated_as_absent(self):
        # mmCIF writes "." and "?" for unknown values.
        with_dots = MINI_CIF.replace("1.00 70.10", ". ?")
        out = su.to_pdb(with_dots)
        first = [l for l in out.splitlines() if l.startswith("ATOM")][0]
        assert first[54:60].strip() == "1.00"
        assert first[60:66].strip() == "0.00"
