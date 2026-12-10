"""Response parsing and HTTP behaviour for all three endpoints. No network.

Covers the shapes that are actually ambiguous in NVIDIA's published docs:

* MolMIM returning ``molecules`` as a JSON-encoded **string**
* MolMIM returning a plain ``generated`` array (self-hosted NIM)
* DiffDock under both documented namings
* a 202 -> poll -> 200 sequence
* 429 and 503 retry then success
"""

from __future__ import annotations

import json

import pytest
import requests
import responses

import bionemo_client as client
import config as cfg
from bionemo_client import (
    BioNeMoError,
    BioNeMoHTTPError,
    BioNeMoTimeout,
    parse_diffdock_response,
    parse_esmfold_response,
    parse_boltz2_response,
    parse_molmim_response,
    parse_openfold2_response,
)

PDB_TEXT = (
    "ATOM      1  N   MET A   1      10.000  10.000  10.000  1.00 85.50           N\n"
    "ATOM      2  CA  MET A   1      11.000  10.000  10.000  1.00 85.50           C\n"
    "ATOM      3  CA  LYS A   2      12.000  12.000  10.000  1.00 70.50           C\n"
    "END\n"
)

#: A minimal but realistically-shaped Boltz-2 mmCIF: tagged loop, named
#: columns, per-residue confidence in B_iso_or_equiv.
CIF_TEXT = """data_prediction_1
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
ATOM 1 N N MET A 1 10.000 10.000 10.000 1.00 88.50
ATOM 2 C CA MET A 1 11.000 10.000 10.000 1.00 88.50
ATOM 3 C C MET A 1 12.000 10.000 10.000 1.00 88.50
ATOM 4 C CA LYS A 2 13.500 12.000 10.000 1.00 92.20
#
"""


SDF_TEXT = """\
ligand
     RDKit          3D

  1  0  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0
M  END
$$$$
"""


# --------------------------------------------------------------------------
# ESMFold
# --------------------------------------------------------------------------


class TestParseEsmfold:
    def test_pdbs_array(self):
        pdb, keys = parse_esmfold_response({"pdbs": [PDB_TEXT]})
        assert pdb == PDB_TEXT
        assert keys["variant"] == "pdbs[0]"

    def test_single_pdb_string_key(self):
        pdb, keys = parse_esmfold_response({"pdb": PDB_TEXT})
        assert pdb == PDB_TEXT
        assert keys["variant"] == "pdb"

    def test_bare_string_response(self):
        pdb, keys = parse_esmfold_response(PDB_TEXT)
        assert pdb == PDB_TEXT
        assert keys["variant"] == "bare_string"

    def test_unknown_key_is_still_found_by_scanning(self):
        pdb, keys = parse_esmfold_response({"something_new": PDB_TEXT})
        assert pdb == PDB_TEXT
        assert keys["variant"].startswith("scan:")

    def test_raises_with_keys_listed_when_nothing_matches(self):
        with pytest.raises(BioNeMoError, match="alpha|Top-level keys|could not"):
            parse_esmfold_response({"alpha": 1, "beta": "no atoms here"})

    def test_string_without_atom_records_is_rejected(self):
        with pytest.raises(BioNeMoError):
            parse_esmfold_response("this is not a structure")


class TestParseOpenfold2:
    """OpenFold2 is the default backend since hosted ESMFold was retired."""

    def test_documented_shape(self):
        payload = {
            "structures_in_ranked_order": [
                {
                    "structure": PDB_TEXT,
                    "format": "pdb",
                    "relaxed": False,
                    "rank_by_confidence": 0,
                    "confidence": 0.87,
                    "model_param_set": 1,
                }
            ],
            "input_id": "egfr",
            "metrics": {},
            "of2_nim_handled_error_message": "no-handled-error",
        }
        pdb, confidence, keys = parse_openfold2_response(payload)
        assert pdb == PDB_TEXT
        assert confidence == pytest.approx(0.87)
        assert keys["variant"] == "structures_in_ranked_order[0].structure"
        assert keys["n_structures"] == 1

    def test_takes_the_top_ranked_structure(self):
        payload = {
            "structures_in_ranked_order": [
                {"structure": PDB_TEXT, "confidence": 0.9},
                {"structure": "ATOM  other\nEND\n", "confidence": 0.2},
            ]
        }
        pdb, confidence, keys = parse_openfold2_response(payload)
        assert pdb == PDB_TEXT
        assert confidence == pytest.approx(0.9)
        assert keys["n_structures"] == 2

    def test_in_band_error_is_raised_despite_http_200(self):
        """OpenFold2 reports some failures in the body, not the status code."""
        with pytest.raises(BioNeMoError, match="sequence contains"):
            parse_openfold2_response(
                {"of2_nim_handled_error_message": "sequence contains invalid chars"}
            )

    def test_no_handled_error_sentinel_is_not_treated_as_an_error(self):
        payload = {
            "structures_in_ranked_order": [{"structure": PDB_TEXT}],
            "of2_nim_handled_error_message": "no-handled-error",
        }
        pdb, _, _ = parse_openfold2_response(payload)
        assert pdb == PDB_TEXT

    def test_missing_confidence_is_none_not_zero(self):
        payload = {"structures_in_ranked_order": [{"structure": PDB_TEXT}]}
        _, confidence, _ = parse_openfold2_response(payload)
        assert confidence is None

    def test_falls_back_to_esmfold_shapes(self):
        """Guards against the configured path being swapped behind our back."""
        pdb, _, keys = parse_openfold2_response({"pdbs": [PDB_TEXT]})
        assert pdb == PDB_TEXT
        assert keys["variant"].startswith("fallback:")

    def test_unparseable_raises_with_keys(self):
        with pytest.raises(BioNeMoError, match="Top-level keys|could not"):
            parse_openfold2_response({"nothing": "useful"})


class TestBackendLimits:
    def test_openfold2_rejects_the_extended_alphabet(self):
        """OpenFold2 allows only the 20 standard residues; ESMFold took X/B/U/O."""
        with pytest.raises(ValueError, match="openfold2"):
            client.validate_sequence("MKTAYX", "openfold2")
        assert client.validate_sequence("MKTAYX", "esmfold") == "MKTAYX"

    def test_length_caps_differ(self):
        assert client.validate_sequence("A" * 1000, "openfold2")
        with pytest.raises(ValueError, match="at most 1000"):
            client.validate_sequence("A" * 1001, "openfold2")
        assert client.validate_sequence("A" * 1024, "esmfold")
        with pytest.raises(ValueError, match="at most 1024"):
            client.validate_sequence("A" * 1025, "esmfold")

    def test_the_real_target_satisfies_the_default_backend(self):
        """1M17 chain A must pass, or the demo cannot fold its own target."""
        import config as cfg

        egfr = (
            "GSHMASGEAPNQALLRILKETEFKKIKVLGSGAFGTVYKGLWIPEGEKVKIPVAIKELREA"
            "TSPKANKEILDEAYVMASVDNPHVCRLLGICLTSTVQLITQLMPFGCLLDYVREHKDNIGS"
            "QYLLNWCVQIAKGMNYLEDRRLVHRDLAARNVLVKTPQHVKITDFGLAKLLGAEEKEYHAE"
            "GGKVPIKWMALESILHRIYTHQSDVWSYGVTVWELMTFGSKPYDGIPASEISSILEKGERL"
            "PQPPICTIDVYMIMVKCWMIDADSRPKFRELIIEFSKMARDPQRYLVIQGDERMHLPSPTD"
            "SNFYRALMDEEDMDDVVDADEYLIPQQG"
        )
        assert len(egfr) == 333
        for backend in cfg.FOLD_BACKENDS:
            assert client.validate_sequence(egfr, backend) == egfr


class TestExtractBfactors:
    def test_reads_ca_atoms_only(self):
        values = client.extract_bfactors(PDB_TEXT)
        assert values == [85.50, 70.50]

    def test_empty_for_no_atoms(self):
        assert client.extract_bfactors("END\n") == []


class TestValidateSequence:
    def test_strips_whitespace_and_uppercases(self):
        assert client.validate_sequence(" mk t\nay ") == "MKTAY"

    def test_rejects_too_long(self):
        with pytest.raises(ValueError, match="at most"):
            client.validate_sequence("A" * 1025)

    def test_rejects_characters_outside_the_alphabet(self):
        with pytest.raises(ValueError, match="alphabet"):
            client.validate_sequence("MKTAYZ1")

    def test_rejects_empty(self):
        with pytest.raises(ValueError, match="empty"):
            client.validate_sequence("   ")


# --------------------------------------------------------------------------
# MolMIM
# --------------------------------------------------------------------------


class TestParseMolmim:
    def test_molecules_as_json_encoded_string(self):
        """The hosted shape: 'molecules' is a *string* of JSON."""
        payload = {
            "molecules": json.dumps(
                [
                    {"sample": "CCO", "score": 0.41},
                    {"sample": "CCCO", "score": 0.52},
                ]
            ),
            "score_type": "QED",
        }
        molecules, score_type, keys = parse_molmim_response(payload)
        assert [m.smiles for m in molecules] == ["CCO", "CCCO"]
        assert [m.score for m in molecules] == [0.41, 0.52]
        assert score_type == "QED"
        assert keys["variant"] == "molecules:json_string"

    def test_molecules_as_already_decoded_list(self):
        payload = {"molecules": [{"sample": "CCO", "score": 0.4}]}
        molecules, _, keys = parse_molmim_response(payload)
        assert molecules[0].smiles == "CCO"
        assert keys["variant"] == "molecules:list"

    def test_generated_plain_array_self_hosted_shape(self):
        payload = {"generated": ["CCO", "CCCO"]}
        molecules, _, keys = parse_molmim_response(payload)
        assert [m.smiles for m in molecules] == ["CCO", "CCCO"]
        assert all(m.score is None for m in molecules)
        assert keys["variant"] == "generated:list"

    def test_score_type_is_carried_through(self):
        payload = {
            "molecules": json.dumps([{"sample": "CCO", "score": 0.4}]),
            "score_type": "tanimoto_similarity",
        }
        _, score_type, _ = parse_molmim_response(payload)
        assert score_type == "tanimoto_similarity"

    def test_alternative_smiles_key_is_accepted(self):
        payload = {"molecules": [{"smiles": "CCO", "qed": 0.4}]}
        molecules, _, _ = parse_molmim_response(payload)
        assert molecules[0].smiles == "CCO"
        assert molecules[0].score == 0.4

    def test_malformed_json_string_raises(self):
        with pytest.raises(BioNeMoError, match="not valid JSON"):
            parse_molmim_response({"molecules": "[{'bad': "})

    def test_missing_molecules_raises_with_keys(self):
        with pytest.raises(BioNeMoError, match="Top-level keys"):
            parse_molmim_response({"unexpected": 1})

    def test_blank_entries_are_skipped(self):
        payload = {"generated": ["CCO", "", "   "]}
        molecules, _, _ = parse_molmim_response(payload)
        assert len(molecules) == 1


# --------------------------------------------------------------------------
# DiffDock
# --------------------------------------------------------------------------


class TestParseDiffdock:
    def test_self_hosted_naming(self):
        payload = {
            "status": "success",
            "ligand_positions": [SDF_TEXT, SDF_TEXT],
            "position_confidence": [-0.5, 0.8],
        }
        poses, confidences, status, keys = parse_diffdock_response(payload)
        assert len(poses) == 2
        assert confidences == [-0.5, 0.8]
        assert status == "success"
        assert keys["pose_variant"] == "ligand_positions:list"
        assert keys["confidence_variant"] == "position_confidence:list"

    def test_model_card_naming(self):
        """The hosted model card names the outputs differently."""
        payload = {
            "docked_ligand": [SDF_TEXT],
            "pose_confidence": [0.42],
        }
        poses, confidences, _, keys = parse_diffdock_response(payload)
        assert len(poses) == 1
        assert confidences == [0.42]
        assert keys["pose_variant"] == "docked_ligand:list"
        assert keys["confidence_variant"] == "pose_confidence:list"

    def test_single_string_pose_and_scalar_confidence(self):
        payload = {"docked_ligand": SDF_TEXT, "pose_confidence": 0.7}
        poses, confidences, _, keys = parse_diffdock_response(payload)
        assert poses == [SDF_TEXT]
        assert confidences == [0.7]
        assert keys["pose_variant"] == "docked_ligand:string"

    def test_poses_without_confidences_are_still_returned(self):
        payload = {"ligand_positions": [SDF_TEXT]}
        poses, confidences, _, _ = parse_diffdock_response(payload)
        assert len(poses) == 1
        assert confidences == []

    def test_failure_status_without_poses_raises(self):
        payload = {"status": "failed", "details": "bad protein"}
        with pytest.raises(BioNeMoError, match="bad protein"):
            parse_diffdock_response(payload)

    def test_missing_poses_raises_with_keys(self):
        with pytest.raises(BioNeMoError, match="Top-level keys"):
            parse_diffdock_response({"status": "success"})

    def test_best_pose_tracks_highest_confidence(self):
        result = client.DockResult(
            poses=["a", "b", "c"], confidences=[0.1, 0.9, 0.5], elapsed_s=1.0
        )
        assert result.best_confidence == 0.9
        assert result.best_pose == "b"

    def test_best_pose_without_confidences_falls_back_to_first(self):
        result = client.DockResult(poses=["a"], confidences=[], elapsed_s=1.0)
        assert result.best_pose == "a"
        assert result.best_confidence is None


# --------------------------------------------------------------------------
# Transport: auth, polling, retries
# --------------------------------------------------------------------------


class TestHeaders:
    def test_bearer_token_comes_from_settings_not_a_literal(self, settings):
        headers = client.build_headers(settings)
        assert headers["Authorization"] == "Bearer test-key-not-real"
        # The published snippets hardcode "Bearer $NVIDIA_API_KEY"; we must not.
        assert "$NVIDIA_API_KEY" not in headers["Authorization"]
        assert headers["NVCF-POLL-SECONDS"] == str(settings.poll_seconds)

    def test_missing_key_raises_actionable_error(self, settings):
        with pytest.raises(RuntimeError, match="NVIDIA_API_KEY"):
            client.build_headers(settings.with_overrides(api_key=None))


class TestInvoke:
    @responses.activate
    def test_plain_200(self, settings, no_sleep):
        responses.post(settings.esmfold_url, json={"pdbs": [PDB_TEXT]}, status=200)
        payload, elapsed = client.invoke(
            settings.esmfold_url, {"sequence": "MK"}, settings, sleep=no_sleep
        )
        assert payload == {"pdbs": [PDB_TEXT]}
        assert elapsed >= 0.0

    @responses.activate
    def test_202_then_poll_until_200(self, settings, no_sleep):
        """The documented async pattern: 202 + NVCF-REQID, then poll /status."""
        req_id = "abc-123"
        responses.post(
            settings.esmfold_url,
            status=202,
            headers={"NVCF-REQID": req_id},
            json={},
        )
        poll_url = f"{settings.status_url}/{req_id}"
        responses.get(poll_url, status=202, json={})
        responses.get(poll_url, status=200, json={"pdbs": [PDB_TEXT]})

        payload, _ = client.invoke(
            settings.esmfold_url, {"sequence": "MK"}, settings, sleep=no_sleep
        )
        assert payload == {"pdbs": [PDB_TEXT]}
        # One POST plus two polls.
        assert len(responses.calls) == 3
        assert no_sleep.calls  # it waited between polls

    @responses.activate
    def test_202_with_reqid_in_body_instead_of_header(self, settings, no_sleep):
        responses.post(settings.esmfold_url, status=202, json={"reqId": "xyz"})
        responses.get(f"{settings.status_url}/xyz", status=200, json={"pdb": PDB_TEXT})
        payload, _ = client.invoke(
            settings.esmfold_url, {"sequence": "MK"}, settings, sleep=no_sleep
        )
        assert payload == {"pdb": PDB_TEXT}

    @responses.activate
    def test_202_without_any_request_id_raises(self, settings, no_sleep):
        responses.post(settings.esmfold_url, status=202, json={})
        with pytest.raises(BioNeMoError, match="NVCF-REQID"):
            client.invoke(
                settings.esmfold_url, {"sequence": "MK"}, settings, sleep=no_sleep
            )

    @responses.activate
    def test_429_is_retried_then_succeeds(self, settings, no_sleep):
        responses.post(
            settings.molmim_url, status=429, headers={"Retry-After": "1"}, json={}
        )
        responses.post(settings.molmim_url, status=200, json={"generated": ["CCO"]})
        payload, _ = client.invoke(
            settings.molmim_url, {"smi": "CCO"}, settings, sleep=no_sleep
        )
        assert payload == {"generated": ["CCO"]}
        assert no_sleep.calls == [1.0]  # honoured Retry-After

    @responses.activate
    def test_503_is_retried_then_succeeds(self, settings, no_sleep):
        responses.post(settings.molmim_url, status=503, json={})
        responses.post(settings.molmim_url, status=200, json={"generated": ["CCO"]})
        payload, _ = client.invoke(
            settings.molmim_url, {"smi": "CCO"}, settings, sleep=no_sleep
        )
        assert payload == {"generated": ["CCO"]}

    @responses.activate
    def test_retries_are_bounded_then_raise(self, settings, no_sleep):
        for _ in range(settings.max_retries + 1):
            responses.post(settings.molmim_url, status=500, json={})
        with pytest.raises(BioNeMoHTTPError) as excinfo:
            client.invoke(
                settings.molmim_url, {"smi": "CCO"}, settings, sleep=no_sleep
            )
        assert excinfo.value.status_code == 500

    @responses.activate
    def test_400_is_not_retried(self, settings, no_sleep):
        responses.post(
            settings.molmim_url, status=422, json={"detail": [{"msg": "bad"}]}
        )
        with pytest.raises(BioNeMoHTTPError) as excinfo:
            client.invoke(
                settings.molmim_url, {"smi": "x"}, settings, sleep=no_sleep
            )
        assert excinfo.value.status_code == 422
        assert len(responses.calls) == 1  # no retry on a client error

    @responses.activate
    def test_302_redirect_is_followed(self, settings, no_sleep):
        """NVCF serves large results via a redirect."""
        big_url = "https://assets.example.com/result.json"
        responses.post(
            settings.diffdock_url, status=302, headers={"Location": big_url}, json={}
        )
        responses.get(big_url, status=200, json={"ligand_positions": [SDF_TEXT]})
        payload, _ = client.invoke(
            settings.diffdock_url, {"protein": "x"}, settings, sleep=no_sleep
        )
        assert payload == {"ligand_positions": [SDF_TEXT]}

    @responses.activate
    def test_non_json_response_raises_clearly(self, settings, no_sleep):
        responses.post(
            settings.esmfold_url, status=200, body="<html>nope</html>",
            content_type="text/html",
        )
        with pytest.raises(BioNeMoError, match="Expected JSON"):
            client.invoke(
                settings.esmfold_url, {"sequence": "MK"}, settings, sleep=no_sleep
            )

    @responses.activate
    def test_deadline_is_enforced(self, settings, no_sleep):
        tight = settings.with_overrides(total_deadline=-1.0)
        responses.post(settings.esmfold_url, status=200, json={})
        with pytest.raises(BioNeMoTimeout):
            client.invoke(
                settings.esmfold_url, {"sequence": "MK"}, tight, sleep=no_sleep
            )


class TestStageCallables:
    @responses.activate
    def test_fold_uses_boltz2_by_default(self, settings, no_sleep):
        """ESMFold is retired and hosted OpenFold2 faults, so Boltz-2 is default."""
        assert settings.fold_backend == "boltz2"
        assert settings.fold_format == "mmcif"
        responses.post(
            settings.boltz2_url,
            json={
                "structures": [
                    {"structure": CIF_TEXT, "format": "mmcif", "name": "prediction_1"}
                ],
                "confidence_scores": [0.87],
                "affinities": {},
            },
            status=200,
        )
        result = client.fold("MKT", settings, sleep=no_sleep)
        assert result.pdb == CIF_TEXT
        assert result.structure_format == "mmcif"
        # Read out of the mmCIF _atom_site loop, not a PDB B-factor column.
        assert result.per_residue_confidence == [88.5, 92.2]
        assert result.reported_confidence == pytest.approx(0.87)
        assert result.raw_keys["backend"] == "boltz2"

        sent = json.loads(responses.calls[0].request.body)
        # Field names are from Boltz-2's published request schema.
        assert sent["polymers"][0]["sequence"] == "MKT"
        assert sent["polymers"][0]["molecule_type"] == "protein"
        # Single-sequence mode: the query as a one-row a3m, which is what
        # NVIDIA's own documented example sends.
        alignment = sent["polymers"][0]["msa"]["uniref90"]["a3m"]["alignment"]
        assert alignment.endswith("MKT")
        assert "ligands" not in sent

    @responses.activate
    def test_fold_can_request_a_binding_affinity(self, settings, no_sleep):
        """Boltz-2 co-folds a ligand and predicts log(IC50) when asked."""
        responses.post(
            settings.boltz2_url,
            json={
                "structures": [{"structure": CIF_TEXT, "format": "mmcif"}],
                "confidence_scores": [0.8],
                "affinities": {
                    "L1": {
                        "affinity_pred_value": [-1.23],
                        "affinity_probability_binary": [0.71],
                    }
                },
            },
            status=200,
        )
        result = client.fold(
            "MKT",
            settings.with_overrides(boltz2_predict_affinity=True),
            sleep=no_sleep,
        )
        assert result.affinities["L1"]["affinity_pred_value"] == [-1.23]

        sent = json.loads(responses.calls[0].request.body)
        ligand = sent["ligands"][0]
        assert ligand["predict_affinity"] is True
        assert ligand["smiles"] == cfg.SEED_SMILES[cfg.CRYSTAL_LIGAND_SEED]

    @responses.activate
    def test_fold_can_still_target_openfold2(self, settings, no_sleep):
        """OpenFold2 stays selectable for when NVIDIA fixes its deployment."""
        of2 = settings.with_overrides(fold_backend="openfold2")
        assert of2.fold_format == "pdb"
        responses.post(
            of2.openfold2_url,
            json={
                "structures_in_ranked_order": [
                    {"structure": PDB_TEXT, "format": "pdb", "confidence": 0.91}
                ],
                "of2_nim_handled_error_message": "no-handled-error",
            },
            status=200,
        )
        result = client.fold("MKT", of2, sleep=no_sleep)
        assert result.pdb == PDB_TEXT
        assert result.structure_format == "pdb"
        assert result.per_residue_confidence == [85.50, 70.50]
        assert result.reported_confidence == pytest.approx(0.91)

        sent = json.loads(responses.calls[0].request.body)
        assert sent["sequence"] == "MKT"
        assert sent["selected_models"] == [1]

    @responses.activate
    def test_fold_can_still_target_a_self_hosted_esmfold(self, settings, no_sleep):
        esmfold = settings.with_overrides(fold_backend="esmfold")
        responses.post(esmfold.esmfold_url, json={"pdbs": [PDB_TEXT]}, status=200)
        result = client.fold("MKT", esmfold, sleep=no_sleep)
        assert result.pdb == PDB_TEXT
        assert result.raw_keys["backend"] == "esmfold"
        assert result.reported_confidence is None
        sent = json.loads(responses.calls[0].request.body)
        assert sent == {"sequence": "MKT"}  # ESMFold took nothing else

    @responses.activate
    def test_generate_sends_the_verified_request_schema(self, settings, no_sleep):
        responses.post(
            settings.molmim_url,
            json={"molecules": json.dumps([{"sample": "CCO", "score": 0.4}])},
            status=200,
        )
        result = client.generate_molecules("CCO", settings, num_molecules=5, sleep=no_sleep)
        sent = json.loads(responses.calls[0].request.body)
        assert sent["smi"] == "CCO"
        assert sent["num_molecules"] == 5
        assert sent["algorithm"] == "CMA-ES"
        assert sent["property_name"] == "QED"
        assert "minimize" in sent and "min_similarity" in sent
        # scaled_radius only applies to the "none" algorithm.
        assert "scaled_radius" not in sent
        assert result.molecules[0].smiles == "CCO"

    @responses.activate
    def test_generate_includes_scaled_radius_for_random_sampling(self, settings, no_sleep):
        responses.post(settings.molmim_url, json={"generated": ["CCO"]}, status=200)
        client.generate_molecules(
            "CCO", settings.with_overrides(molmim_algorithm="none"), sleep=no_sleep
        )
        sent = json.loads(responses.calls[0].request.body)
        assert "scaled_radius" in sent

    @responses.activate
    def test_dock_sends_the_verified_request_schema(self, settings, no_sleep):
        responses.post(
            settings.diffdock_url,
            json={"ligand_positions": [SDF_TEXT], "position_confidence": [0.3]},
            status=200,
        )
        result = client.dock(PDB_TEXT, SDF_TEXT, settings, sleep=no_sleep)
        sent = json.loads(responses.calls[0].request.body)
        assert sent["ligand_file_type"] == "sdf"
        assert sent["num_poses"] == settings.dock_num_poses
        assert sent["steps"] == settings.dock_steps
        assert sent["time_divisions"] == settings.dock_time_divisions
        assert sent["save_trajectory"] is False
        assert result.confidences == [0.3]

    def test_dock_rejects_an_unsupported_ligand_file_type(self, settings):
        with pytest.raises(ValueError, match="ligand_file_type"):
            client.dock(PDB_TEXT, "x", settings, ligand_file_type="pdb")


class TestParseBoltz2:
    """Schema verified against Boltz-2's published OpenAPI spec.

    structures: [{structure, format(const "mmcif"), name, source}]
    confidence_scores: [float]
    affinities: {ligand_id: {affinity_pred_value, affinity_probability_binary}}
    """

    def test_reads_structure_format_and_confidence(self):
        text, fmt, conf, aff, keys = parse_boltz2_response(
            {
                "structures": [
                    {"structure": CIF_TEXT, "format": "mmcif", "name": "p1"}
                ],
                "confidence_scores": [0.87, 0.5],
                "affinities": {},
            }
        )
        assert text == CIF_TEXT
        assert fmt == "mmcif"
        assert conf == pytest.approx(0.87)
        assert aff == {}
        assert keys["fold_variant"] == "structures[0].structure"
        assert keys["n_structures"] == 1

    def test_takes_the_first_of_several_diffusion_samples(self):
        text, _, conf, _, keys = parse_boltz2_response(
            {
                "structures": [
                    {"structure": "data_a", "format": "mmcif"},
                    {"structure": "data_b", "format": "mmcif"},
                ],
                "confidence_scores": [0.9, 0.4],
            }
        )
        assert text == "data_a"
        assert conf == pytest.approx(0.9)
        assert keys["n_structures"] == 2

    def test_affinities_are_carried_through_verbatim(self):
        _, _, _, aff, keys = parse_boltz2_response(
            {
                "structures": [{"structure": CIF_TEXT, "format": "mmcif"}],
                "affinities": {
                    "L1": {
                        "affinity_pred_value": [-1.5],
                        "affinity_probability_binary": [0.8],
                    }
                },
            }
        )
        assert aff["L1"]["affinity_pred_value"] == [-1.5]
        assert keys["affinity_ligands"] == ["L1"]

    def test_format_defaults_to_mmcif_when_absent(self):
        _, fmt, _, _, _ = parse_boltz2_response(
            {"structures": [{"structure": CIF_TEXT}]}
        )
        assert fmt == "mmcif"

    def test_response_format_wins_over_the_spec_const(self):
        # Trust what arrived over what the spec promised.
        _, fmt, _, _, _ = parse_boltz2_response(
            {"structures": [{"structure": PDB_TEXT, "format": "PDB"}]}
        )
        assert fmt == "pdb"

    def test_missing_confidence_is_none_not_zero(self):
        _, _, conf, _, _ = parse_boltz2_response(
            {"structures": [{"structure": CIF_TEXT, "format": "mmcif"}]}
        )
        assert conf is None

    def test_unparseable_confidence_does_not_sink_the_structure(self):
        text, _, conf, _, _ = parse_boltz2_response(
            {
                "structures": [{"structure": CIF_TEXT, "format": "mmcif"}],
                "confidence_scores": ["not-a-number"],
            }
        )
        assert text == CIF_TEXT
        assert conf is None

    def test_no_structures_array_is_an_error(self):
        with pytest.raises(BioNeMoError, match="no 'structures' array"):
            parse_boltz2_response({"confidence_scores": [0.9]})

    def test_empty_structure_text_is_an_error(self):
        with pytest.raises(BioNeMoError, match="is empty"):
            parse_boltz2_response({"structures": [{"structure": "  "}]})

    def test_non_object_payload_is_an_error(self):
        with pytest.raises(BioNeMoError, match="not an object"):
            parse_boltz2_response([1, 2, 3])


class TestTimeoutHandling:
    """A socket timeout shorter than the poll window is self-inflicted.

    NVCF-POLL-SECONDS asks the service to hold the connection open while the
    job runs. Boltz-2 hung in CAI because the socket timeout was 120s against
    a 300s poll window, so the client aborted its own request and retried --
    starting a fresh inference each time.
    """

    def test_socket_timeout_always_exceeds_the_poll_window(self, settings):
        assert settings.http_timeout > settings.poll_seconds
        # NVIDIA's own snippet pairs a 300s poll with a 400s --max-time.
        tight = settings.with_overrides(request_timeout=10.0, poll_seconds=300)
        assert tight.http_timeout >= 360.0

    def test_a_longer_request_timeout_still_wins(self, settings):
        generous = settings.with_overrides(request_timeout=900.0, poll_seconds=60)
        assert generous.http_timeout == pytest.approx(900.0)

    @responses.activate
    def test_a_timeout_is_retried_once_not_five_times(self, settings, no_sleep):
        """Each retry is a new expensive inference, so the budget is small."""
        responses.post(settings.boltz2_url, body=requests.exceptions.ReadTimeout())

        with pytest.raises(BioNeMoError, match="BIONEMO_TIMEOUT"):
            client.invoke(settings.boltz2_url, {"polymers": []}, settings,
                          sleep=no_sleep)

        # One attempt plus one retry -- not settings.max_retries (3).
        assert len(responses.calls) == client.TIMEOUT_RETRIES + 1

    @responses.activate
    def test_a_connection_error_still_gets_the_full_retry_budget(
        self, settings, no_sleep
    ):
        # Nothing reached the service, so retrying costs nothing.
        responses.post(
            settings.boltz2_url, body=requests.exceptions.ConnectionError()
        )
        with pytest.raises(BioNeMoError):
            client.invoke(settings.boltz2_url, {"polymers": []}, settings,
                          sleep=no_sleep)
        assert len(responses.calls) == settings.max_retries + 1

    @responses.activate
    def test_the_timeout_message_names_the_knobs_to_turn(self, settings, no_sleep):
        responses.post(settings.boltz2_url, body=requests.exceptions.ReadTimeout())
        with pytest.raises(BioNeMoError) as caught:
            client.invoke(settings.boltz2_url, {"polymers": []}, settings,
                          sleep=no_sleep)
        message = str(caught.value)
        assert "NVCF-POLL-SECONDS" in message
        assert "BIONEMO_DEADLINE" in message


class TestGatewayTimeouts:
    """A 504 with an empty body is the gateway giving up, not a bad request.

    Boltz-2 returned 504 in CAI after minutes, because we asked for a 300s
    connection hold instead of taking the 202 + request-id path. Retrying it
    five times multiplied the wait by five and told us nothing new.
    """

    def test_the_poll_window_is_short_enough_to_get_a_request_id(self, settings):
        # A long hold makes the gateway block and then 504. A short one hands
        # back 202 + NVCF-REQID, and polling takes over with visible progress.
        assert settings.poll_seconds <= 60
        assert settings.http_timeout > settings.poll_seconds

    @responses.activate
    def test_a_504_is_retried_once_not_five_times(self, settings, no_sleep):
        responses.post(settings.boltz2_url, body="", status=504)
        with pytest.raises(BioNeMoHTTPError) as caught:
            client.invoke(settings.boltz2_url, {"polymers": []}, settings,
                          sleep=no_sleep)
        assert len(responses.calls) == client.TIMEOUT_RETRIES + 1
        message = str(caught.value)
        assert "NVCF-POLL-SECONDS" in message
        assert "empty body" in message

    @responses.activate
    def test_a_500_still_gets_the_full_budget(self, settings, no_sleep):
        # A deterministic 500 is usually a rejected payload, and retrying is
        # cheap enough to confirm it is deterministic.
        responses.post(settings.boltz2_url, json={"error": "nope"}, status=500)
        with pytest.raises(BioNeMoHTTPError):
            client.invoke(settings.boltz2_url, {"polymers": []}, settings,
                          sleep=no_sleep)
        assert len(responses.calls) == settings.max_retries + 1

    @responses.activate
    def test_a_202_is_taken_to_the_status_endpoint(self, settings, no_sleep):
        """The async path: accept, then poll, rather than holding a socket."""
        responses.post(
            settings.boltz2_url,
            json={},
            status=202,
            headers={"NVCF-REQID": "abc-123"},
        )
        responses.get(
            f"{settings.status_url}/abc-123",
            json={
                "structures": [{"structure": CIF_TEXT, "format": "mmcif"}],
                "confidence_scores": [0.9],
            },
            status=200,
        )
        payload, _ = client.invoke(
            settings.boltz2_url, {"polymers": []}, settings, sleep=no_sleep
        )
        text, fmt, conf, _, _ = parse_boltz2_response(payload)
        assert fmt == "mmcif"
        assert conf == pytest.approx(0.9)
