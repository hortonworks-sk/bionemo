"""MolMIM's undocumented request invariant, and deterministic 5xx handling.

Both of these come from a real failure. The pipeline sent num_molecules=30 with
particles=20 and got five identical HTTP 500s over 70 seconds, with the real
cause -- a Python ``AssertionError`` inside a Triton traceback -- buried in the
response body. The smoke test had passed, because its smaller numbers happened
to satisfy an invariant nobody had written down.
"""

from __future__ import annotations

import pytest
import responses

import bionemo_client as client
import config as cfg

#: The body MolMIM actually returned, trimmed. Note the shape: HTTP 500 on the
#: wire, "[400]" in the body, and an AssertionError naming the two parameters.
MOLMIM_REJECTION = (
    '{"error":"Unknown error: [400] Failed to process the request(s) for model '
    "instance 'generator_0', message: TritonModelException: Traceback (most "
    'recent call last):\\n  File \\"/opt/nvidia/model/molmim/1/model.py\\", line '
    "410, in controlled_generation\\n    assert num_samples <= popsize, "
    'f\\"num_samples ({num_samples}) is larger than popsize ({popsize})\\"\\n'
    'AssertionError: num_samples (30) is larger than popsize (20)"}'
)


class TestMolmimInvariant:
    """``num_molecules`` must not exceed ``particles``.

    The published schema gives the two ranges independently -- num_molecules
    1-100, particles 2-1000 -- and never mentions that one bounds the other.
    """

    def test_particles_are_raised_to_meet_num_molecules(self, settings):
        body = client.molmim_payload(
            "CCO", settings.with_overrides(
                molmim_num_molecules=30, molmim_particles=20
            )
        )
        assert body["num_molecules"] == 30
        assert body["particles"] == 30

    def test_a_generous_particle_count_is_left_alone(self, settings):
        body = client.molmim_payload(
            "CCO", settings.with_overrides(
                molmim_num_molecules=10, molmim_particles=200
            )
        )
        assert body["particles"] == 200

    def test_the_shipped_defaults_satisfy_the_invariant(self):
        # The regression that started this: defaults that the service rejects.
        body = client.molmim_payload(cfg.SEED_SMILES["erlotinib"], cfg.Settings())
        assert body["num_molecules"] <= body["particles"]

    def test_a_per_call_override_also_raises_particles(self, settings):
        body = client.molmim_payload(
            "CCO",
            settings.with_overrides(molmim_particles=5),
            num_molecules=40,
        )
        assert body["num_molecules"] == 40
        assert body["particles"] == 40

    def test_scaled_radius_only_accompanies_plain_sampling(self, settings):
        cma = client.molmim_payload("CCO", settings)
        assert "scaled_radius" not in cma
        plain = client.molmim_payload(
            "CCO", settings.with_overrides(molmim_algorithm="none")
        )
        assert "scaled_radius" in plain


class TestUpstreamClientErrorsAreNotRetried:
    """A 5xx wrapping an upstream 4xx is deterministic -- retrying wastes time."""

    @responses.activate
    def test_a_wrapped_400_is_raised_on_the_first_attempt(
        self, settings, no_sleep
    ):
        responses.post(settings.molmim_url, body=MOLMIM_REJECTION, status=500)

        with pytest.raises(client.BioNeMoHTTPError) as caught:
            client.generate_molecules("CCO", settings, sleep=no_sleep)

        assert len(responses.calls) == 1, "a deterministic rejection was retried"
        message = str(caught.value)
        assert "Not retried" in message
        assert "upstream 400" in message
        # The real cause stays visible rather than being summarised away.
        assert "num_samples" in message

    @responses.activate
    def test_a_plain_500_is_still_retried(self, settings, no_sleep):
        # No upstream status in the body, so it may well be transient.
        responses.post(settings.molmim_url, json={"error": "boom"}, status=500)
        with pytest.raises(client.BioNeMoHTTPError):
            client.generate_molecules("CCO", settings, sleep=no_sleep)
        assert len(responses.calls) == settings.max_retries + 1

    @responses.activate
    def test_a_429_is_still_retried(self, settings, no_sleep):
        # Rate limiting is exactly what backoff is for.
        responses.post(settings.molmim_url, json={"error": "slow down"}, status=429)
        with pytest.raises(client.BioNeMoHTTPError):
            client.generate_molecules("CCO", settings, sleep=no_sleep)
        assert len(responses.calls) == settings.max_retries + 1

    def test_the_detector_is_narrow(self):
        """Only a bracketed 4xx counts, so ordinary numbers do not trip it."""
        import requests

        def body(text: str) -> requests.Response:
            response = requests.Response()
            response._content = text.encode()
            return response

        assert client._upstream_client_error(body("[400] rejected")) == "400"
        assert client._upstream_client_error(body("[422] bad field")) == "422"
        assert client._upstream_client_error(body("[500] upstream died")) is None
        assert client._upstream_client_error(body("took [40] seconds")) is None
        assert client._upstream_client_error(body("transient failure")) is None
