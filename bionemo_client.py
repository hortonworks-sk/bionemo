"""HTTP client for the NVIDIA-hosted BioNeMo endpoints.

Three stateless callables -- :func:`fold`, :func:`generate_molecules` and
:func:`dock` -- each take explicit inputs and return a dataclass. They hold no
state and do no caching, so they can be wrapped as LLM tools unchanged.

Everything about the wire protocol lives in :func:`invoke`:

* bearer auth built from the environment (never hardcoded)
* ``NVCF-POLL-SECONDS`` request header
* HTTP 202 -> read the request id from the ``NVCF-REQID`` response header
  (case-insensitively) or a ``reqId`` body field, then poll
  ``GET {status_url}/{req_id}`` until it stops returning 202
* HTTP 302 -> follow the ``Location`` header (NVCF serves large results this way)
* HTTP 429 / 5xx -> exponential backoff with jitter, honouring ``Retry-After``
* a bounded retry count *and* an overall wall-clock deadline

Schema notes, from checking the live API reference rather than memory:

* Request bodies are verified. ESMFold takes ``{"sequence": str}``; MolMIM takes
  ``smi``/``algorithm``/``num_molecules``/...; DiffDock takes
  ``protein``/``ligand``/``ligand_file_type``/...
* Two *response* schemas are genuinely ambiguous, because the hosted OpenAPI
  documents an empty 200 body. MolMIM's hosted example returns ``molecules`` as
  a JSON-encoded *string*, while the self-hosted NIM returns a plain
  ``generated`` array. DiffDock's self-hosted docs and NVIDIA's own notebooks
  use ``ligand_positions``/``position_confidence``, but the hosted model card
  names the outputs ``docked_ligand``/``pose_confidence``. ESMFold's response
  key is not documented anywhere we could find.

So each parser accepts every documented spelling and records which one it
actually saw in ``raw_keys``. That value is persisted into ``run_meta.json``,
which is how the first real run resolves these schemas instead of us guessing.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import requests

import config as cfg
from config import (
    FOLD_BOLTZ2,
    FOLD_ESMFOLD,
    FOLD_LIMITS,
    FOLD_OPENFOLD2,
    Settings,
)

logger = logging.getLogger(__name__)

#: Status codes we retry rather than raise on.
#: A timed-out request may still be running server-side with no id to recover
#: it, so retries are capped well below ``Settings.max_retries`` -- each retry
#: starts a fresh inference and burns credits for nothing.
TIMEOUT_RETRIES = 1

RETRY_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

#: Gateway timeouts, where the job has most likely been accepted and is still
#: running somewhere upstream. Retrying hammers a busy service and each attempt
#: costs a full poll window, so these share the stingy timeout budget rather
#: than the general one.
GATEWAY_TIMEOUT_STATUS = frozenset({408, 504})

#: Response header carrying the async request id. HTTP headers are
#: case-insensitive and ``requests`` handles that for us, but NVIDIA's own docs
#: write it both ways, so we also check a few spellings in the body.
REQID_HEADER = "NVCF-REQID"
REQID_BODY_KEYS = ("reqId", "req_id", "requestId", "request_id")


class BioNeMoError(RuntimeError):
    """Any failure talking to a BioNeMo endpoint."""


class BioNeMoHTTPError(BioNeMoError):
    """Non-retryable HTTP error, with the response body for diagnosis."""

    def __init__(self, status_code: int, url: str, body: str) -> None:
        self.status_code = status_code
        self.url = url
        self.body = body[:2000]
        super().__init__(f"HTTP {status_code} from {url}: {self.body}")


class BioNeMoTimeout(BioNeMoError):
    """The overall deadline elapsed while retrying or polling."""


# --------------------------------------------------------------------------
# Result types
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldResult:
    #: The structure text exactly as the model returned it. For Boltz-2 that is
    #: mmCIF; for OpenFold2/ESMFold, PDB records. Named ``pdb`` for history --
    #: check :attr:`structure_format` before parsing it.
    pdb: str
    per_residue_confidence: list[float]
    mean_confidence: float
    elapsed_s: float
    #: Backend-reported model confidence, when the service supplies one
    #: (OpenFold2 does; ESMFold did not). Distinct from the per-residue
    #: B-factor values above.
    reported_confidence: float | None = None
    #: ``"mmcif"`` or ``"pdb"``. 3Dmol.js reads both, so the viewer needs no
    #: conversion; only the DiffDock request does.
    structure_format: str = "pdb"
    #: Boltz-2 affinity predictions, keyed by ligand id, when requested.
    affinities: dict[str, Any] = field(default_factory=dict)
    raw_keys: dict[str, Any] = field(default_factory=dict)

    @property
    def structure(self) -> str:
        """The structure text, under a name that does not imply a format."""
        return self.pdb


@dataclass(frozen=True)
class GeneratedMolecule:
    smiles: str
    score: float | None = None


@dataclass(frozen=True)
class GenerateResult:
    molecules: list[GeneratedMolecule]
    score_type: str | None
    elapsed_s: float
    raw_keys: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DockResult:
    poses: list[str]
    confidences: list[float]
    elapsed_s: float
    status: str | None = None
    raw_keys: dict[str, Any] = field(default_factory=dict)

    @property
    def best_confidence(self) -> float | None:
        return max(self.confidences) if self.confidences else None

    @property
    def best_pose(self) -> str | None:
        if not self.poses:
            return None
        if not self.confidences:
            return self.poses[0]
        best = max(range(len(self.confidences)), key=self.confidences.__getitem__)
        return self.poses[best] if best < len(self.poses) else self.poses[0]


# --------------------------------------------------------------------------
# Transport
# --------------------------------------------------------------------------


def build_headers(settings: Settings) -> dict[str, str]:
    """Auth + content headers.

    Note: the Python snippets published on build.nvidia.com hardcode the literal
    string ``"Bearer $NVIDIA_API_KEY"``, which Python never expands. We read the
    key from the environment via :class:`Settings` instead.
    """
    return {
        "Authorization": f"Bearer {settings.require_api_key()}",
        "Accept": "application/json",
        "Content-Type": "application/json",
        "NVCF-POLL-SECONDS": str(settings.poll_seconds),
    }


def _upstream_client_error(response: requests.Response) -> str | None:
    """Return an upstream 4xx code quoted in a 5xx body, if there is one.

    NVCF wraps a model container's own rejection in an HTTP 500 whose body
    carries the real status, e.g. ``"Unknown error: [400] Failed to process
    the request(s)..."``. That is a deterministic client error dressed as a
    server error, so it must not be retried. The check is deliberately narrow:
    a bracketed 4xx near the start of the body, nothing cleverer.
    """
    try:
        body = response.text or ""
    except Exception:  # pragma: no cover - defensive
        return None
    match = re.search(r"\[(4\d\d)\]", body[:400])
    return match.group(1) if match else None


def _payload_size(payload: Mapping[str, Any]) -> int:
    """Serialized size of a request body, in bytes."""
    try:
        return len(json.dumps(dict(payload)).encode("utf-8"))
    except (TypeError, ValueError):
        return -1


def _format_bytes(size: int) -> str:
    if size < 0:
        return "unknown size"
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KiB"
    return f"{size / (1024 * 1024):.1f} MiB"


def _retry_after_seconds(response: requests.Response, attempt: int, base: float) -> float:
    """Honour ``Retry-After`` when present, else exponential backoff + jitter."""
    header = response.headers.get("Retry-After")
    if header:
        try:
            return max(0.0, float(header))
        except ValueError:
            pass  # could be an HTTP-date; fall through to backoff
    return (base ** attempt) + random.uniform(0.0, 1.0)


def _extract_req_id(response: requests.Response) -> str | None:
    req_id = response.headers.get(REQID_HEADER)
    if req_id:
        return req_id.strip()
    try:
        body = response.json()
    except ValueError:
        return None
    if isinstance(body, Mapping):
        for key in REQID_BODY_KEYS:
            value = body.get(key)
            if value:
                return str(value).strip()
    return None


def _json_or_error(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise BioNeMoError(
            f"Expected JSON from {response.url} but got "
            f"{response.headers.get('Content-Type')!r}: {response.text[:500]!r}"
        ) from exc


def invoke(
    url: str,
    payload: Mapping[str, Any],
    settings: Settings,
    *,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Any, float]:
    """POST ``payload`` to ``url``, handling retries, 202 polling and 302.

    Returns ``(parsed_json, elapsed_seconds)``. Raises :class:`BioNeMoError`
    subclasses on failure. ``sleep`` is injectable so tests run instantly.
    """
    owns_session = session is None
    session = session or requests.Session()
    headers = build_headers(settings)
    started = time.monotonic()
    deadline = started + settings.total_deadline

    def remaining() -> float:
        return deadline - time.monotonic()

    try:
        response: requests.Response | None = None
        for attempt in range(settings.max_retries + 1):
            if remaining() <= 0:
                raise BioNeMoTimeout(
                    f"Deadline of {settings.total_deadline}s elapsed before "
                    f"{url} returned a result."
                )
            try:
                response = session.post(
                    url,
                    headers=headers,
                    json=dict(payload),
                    timeout=settings.http_timeout,
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                # A read timeout is not a lost request: the service may still
                # be running the job, and we have no request id to reattach to
                # it. Retrying starts a *second* inference, so these get one
                # retry rather than the full budget -- five concurrent folds
                # would burn credits to no purpose.
                timed_out = isinstance(
                    exc, (requests.Timeout, requests.exceptions.ReadTimeout)
                )
                budget = TIMEOUT_RETRIES if timed_out else settings.max_retries
                if attempt >= budget:
                    hint = ""
                    if timed_out:
                        hint = (
                            f" The socket timeout was {settings.http_timeout:.0f}s "
                            f"against NVCF-POLL-SECONDS={settings.poll_seconds}. "
                            f"If the model legitimately takes longer, raise "
                            f"BIONEMO_TIMEOUT (and BIONEMO_DEADLINE, currently "
                            f"{settings.total_deadline:.0f}s)."
                        )
                    raise BioNeMoError(
                        f"Request to {url} failed: {exc}.{hint}"
                    ) from exc
                delay = (settings.backoff_base**attempt) + random.uniform(0.0, 1.0)
                logger.warning(
                    "%s on %s after %.0fs (attempt %d/%d); retrying in %.1fs",
                    type(exc).__name__, url, settings.http_timeout,
                    attempt + 1, budget, delay,
                )
                sleep(min(delay, max(remaining(), 0.0)))
                continue

            if response.status_code in RETRY_STATUS:
                # A 5xx whose body reveals an upstream 4xx is our fault and is
                # deterministic: retrying it just multiplies the wait. MolMIM
                # reports a rejected parameter combination this way -- HTTP 500
                # wrapping "[400] ... AssertionError" -- and five identical
                # retries cost 70s and taught us nothing.
                upstream = _upstream_client_error(response)
                if upstream:
                    raise BioNeMoHTTPError(
                        response.status_code, url,
                        response.text
                        + " | Not retried: the body reports an upstream "
                        + f"{upstream} error, so the request itself is being "
                        + "rejected and retrying cannot help.",
                    )
                gateway = response.status_code in GATEWAY_TIMEOUT_STATUS
                budget = TIMEOUT_RETRIES if gateway else settings.max_retries
                if attempt >= budget:
                    detail = ""
                    if gateway:
                        detail = (
                            f" The gateway timed out after "
                            f"{time.monotonic() - started:.0f}s with "
                            f"NVCF-POLL-SECONDS={settings.poll_seconds}. The job "
                            f"may still be running upstream; there is no request "
                            f"id to reattach to it."
                        )
                    raise BioNeMoHTTPError(
                        response.status_code, url,
                        (response.text or "<empty body>") + detail,
                    )
                delay = _retry_after_seconds(response, attempt, settings.backoff_base)
                # Include the body and the elapsed time: a deterministic 5xx is
                # usually a rejected payload, and a slow one is a timeout.
                logger.warning(
                    "HTTP %d from %s after %.0fs (attempt %d/%d, request %s); "
                    "retrying in %.1fs. Response: %s",
                    response.status_code, url, time.monotonic() - started,
                    attempt + 1, budget,
                    _format_bytes(_payload_size(payload)), delay,
                    (response.text or "<empty body>")[:300],
                )
                sleep(min(delay, max(remaining(), 0.0)))
                continue
            break

        if response is None:  # pragma: no cover - loop always assigns or raises
            raise BioNeMoError(f"No response from {url}")

        result = _resolve(response, settings, session, headers, sleep, deadline)
        return result, time.monotonic() - started
    finally:
        if owns_session:
            session.close()


def _resolve(
    response: requests.Response,
    settings: Settings,
    session: requests.Session,
    headers: Mapping[str, str],
    sleep: Callable[[float], None],
    deadline: float,
) -> Any:
    """Turn a POST response into a parsed result, polling or redirecting."""
    polls = 0
    # The request id arrives once, on the first 202. Poll responses are also
    # 202s but carry no NVCF-REQID header, so it has to be remembered rather
    # than re-read on every iteration.
    req_id: str | None = None
    while True:
        if time.monotonic() > deadline:
            raise BioNeMoTimeout(
                f"Deadline elapsed after {polls} status poll(s) for {response.url}."
            )

        status = response.status_code

        if status == 200:
            return _json_or_error(response)

        if status in (301, 302, 303, 307, 308):
            location = response.headers.get("Location")
            if not location:
                raise BioNeMoError(
                    f"HTTP {status} from {response.url} without a Location header."
                )
            logger.info("Following HTTP %d redirect for large result.", status)
            response = session.get(
                location, headers=dict(headers), timeout=settings.http_timeout,
                allow_redirects=True,
            )
            continue

        if status == 202:
            req_id = _extract_req_id(response) or req_id
            if not req_id:
                raise BioNeMoError(
                    f"HTTP 202 from {response.url} but no {REQID_HEADER} header "
                    f"or request-id body field was present."
                )
            poll_url = f"{settings.status_url.rstrip('/')}/{req_id}"
            delay = min(2.0 + polls, 10.0)
            polls += 1
            logger.info(
                "Request accepted (202); polling %s (poll %d) in %.1fs",
                poll_url, polls, delay,
            )
            sleep(min(delay, max(deadline - time.monotonic(), 0.0)))
            response = session.get(
                poll_url, headers=dict(headers), timeout=settings.http_timeout,
                allow_redirects=False,
            )
            continue

        if status in RETRY_STATUS:
            delay = _retry_after_seconds(response, min(polls, 4), settings.backoff_base)
            polls += 1
            if polls > settings.max_retries:
                raise BioNeMoHTTPError(status, response.url, response.text)
            sleep(min(delay, max(deadline - time.monotonic(), 0.0)))
            response = session.get(
                response.url, headers=dict(headers),
                timeout=settings.http_timeout, allow_redirects=False,
            )
            continue

        raise BioNeMoHTTPError(status, response.url, response.text)


# --------------------------------------------------------------------------
# Parsers (pure, unit-tested directly)
# --------------------------------------------------------------------------


def _top_level_keys(payload: Any) -> list[str]:
    return sorted(payload) if isinstance(payload, Mapping) else []


def parse_esmfold_response(payload: Any) -> tuple[str, dict[str, Any]]:
    """Extract PDB text from an ESMFold response.

    The hosted response key is **not documented** -- the model page says the
    output is "PDB (text file)" while its snippet calls ``.json()``. We accept
    every plausible shape and report which one matched.
    """
    if isinstance(payload, str):
        if "ATOM" not in payload:
            raise BioNeMoError("ESMFold returned a string with no ATOM records.")
        return payload, {"variant": "bare_string", "keys": []}

    if not isinstance(payload, Mapping):
        raise BioNeMoError(
            f"Unexpected ESMFold response type: {type(payload).__name__}"
        )

    keys = _top_level_keys(payload)

    # list-valued keys first: {"pdbs": ["ATOM ..."]}
    for key in ("pdbs", "structures", "outputs"):
        value = payload.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and value:
            first = value[0]
            if isinstance(first, str) and "ATOM" in first:
                return first, {"variant": f"{key}[0]", "keys": keys}

    # string-valued keys: {"pdb": "ATOM ..."}
    for key in ("pdb", "structure", "pdb_string", "output", "result"):
        value = payload.get(key)
        if isinstance(value, str) and "ATOM" in value:
            return value, {"variant": key, "keys": keys}

    # last resort: any string value that looks like a PDB
    for key, value in payload.items():
        if isinstance(value, str) and "ATOM" in value and "\n" in value:
            return value, {"variant": f"scan:{key}", "keys": keys}

    raise BioNeMoError(
        "Could not find PDB text in the ESMFold response. Top-level keys were: "
        f"{keys}. Run smoke_test.py --dump-raw and share the shape."
    )


def parse_molmim_response(payload: Any) -> tuple[list[GeneratedMolecule], str | None, dict[str, Any]]:
    """Extract generated molecules from a MolMIM response.

    Handles all three documented shapes:

    1. hosted: ``{"molecules": "[{\\"sample\\": \\"C\\", \\"score\\": 0.5}]"}``
       -- a JSON-encoded *string*
    2. the same already decoded into a list of dicts
    3. self-hosted NIM: ``{"generated": ["C", "CC"]}`` -- a plain SMILES array
    """
    if not isinstance(payload, Mapping):
        raise BioNeMoError(
            f"Unexpected MolMIM response type: {type(payload).__name__}"
        )

    keys = _top_level_keys(payload)
    score_type = payload.get("score_type")
    if score_type is not None and not isinstance(score_type, str):
        score_type = str(score_type)

    raw = payload.get("molecules")
    variant: str | None = None

    # Shape 1: JSON-encoded string.
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise BioNeMoError(
                f"MolMIM 'molecules' was a string but not valid JSON: {raw[:200]!r}"
            ) from exc
        variant = "molecules:json_string"

    # Shape 2: already a list.
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        variant = variant or "molecules:list"
        molecules = [m for m in (_coerce_molecule(item) for item in raw) if m]
        if molecules:
            return molecules, score_type, {"variant": variant, "keys": keys}

    # Shape 3: self-hosted plain array of SMILES.
    generated = payload.get("generated")
    if isinstance(generated, Sequence) and not isinstance(generated, (str, bytes)):
        molecules = [m for m in (_coerce_molecule(item) for item in generated) if m]
        if molecules:
            return molecules, score_type, {"variant": "generated:list", "keys": keys}

    raise BioNeMoError(
        "Could not find generated molecules in the MolMIM response. Top-level "
        f"keys were: {keys}. Run smoke_test.py --dump-raw and share the shape."
    )


def _coerce_molecule(item: Any) -> GeneratedMolecule | None:
    """Turn one MolMIM list entry into a :class:`GeneratedMolecule`."""
    if isinstance(item, str):
        return GeneratedMolecule(smiles=item) if item.strip() else None

    if isinstance(item, Mapping):
        smiles = None
        for key in ("sample", "smiles", "smi", "molecule"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                smiles = value.strip()
                break
        if not smiles:
            return None
        score = None
        for key in ("score", "qed", "value", "property"):
            value = item.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                score = float(value)
                break
        return GeneratedMolecule(smiles=smiles, score=score)

    return None


def parse_diffdock_response(payload: Any) -> tuple[list[str], list[float], str | None, dict[str, Any]]:
    """Extract poses and confidences from a DiffDock response.

    The hosted 200 schema is empty in the published spec, and two different
    namings are documented. The self-hosted NIM docs and NVIDIA's notebooks use
    ``ligand_positions`` / ``position_confidence``; the hosted model card lists
    ``docked_ligand`` / ``pose_confidence``. We read either.
    """
    if not isinstance(payload, Mapping):
        raise BioNeMoError(
            f"Unexpected DiffDock response type: {type(payload).__name__}"
        )

    keys = _top_level_keys(payload)
    status = payload.get("status")
    status = str(status) if status is not None else None

    # Surface an explicit server-side failure rather than reporting zero poses.
    if status and status.lower() not in {"success", "ok", "completed", "done"}:
        details = payload.get("details") or payload.get("detail")
        if not any(k in payload for k in ("ligand_positions", "docked_ligand")):
            raise BioNeMoError(
                f"DiffDock reported status {status!r}: {details!r}"
            )

    poses: list[str] = []
    pose_variant = None
    for key in ("ligand_positions", "docked_ligand", "ligand_poses", "poses"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            poses = [value]
            pose_variant = f"{key}:string"
            break
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            poses = [str(v) for v in value if isinstance(v, str) and v.strip()]
            if poses:
                pose_variant = f"{key}:list"
                break

    confidences: list[float] = []
    conf_variant = None
    for key in ("position_confidence", "pose_confidence", "confidence", "confidences"):
        value = payload.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            confidences = [float(value)]
            conf_variant = f"{key}:scalar"
            break
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            numeric = [
                float(v)
                for v in value
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            if numeric:
                confidences = numeric
                conf_variant = f"{key}:list"
                break

    if not poses:
        raise BioNeMoError(
            "Could not find docked poses in the DiffDock response. Top-level "
            f"keys were: {keys}. Run smoke_test.py --dump-raw and share the shape."
        )

    raw_keys = {
        "keys": keys,
        "pose_variant": pose_variant,
        "confidence_variant": conf_variant,
        "n_poses": len(poses),
        "n_confidences": len(confidences),
    }
    return poses, confidences, status, raw_keys


# --------------------------------------------------------------------------
# Stage callables
# --------------------------------------------------------------------------


def validate_sequence(sequence: str, backend: str = FOLD_OPENFOLD2) -> str:
    """Normalise and validate a sequence against the backend's documented limits.

    The two backends differ: OpenFold2 enforces the 20 standard amino acids and
    a 1000-residue cap, while ESMFold also accepted X/B/U/O up to 1024. Checking
    locally turns a server-side 422 into an actionable message.
    """
    max_length, alphabet = FOLD_LIMITS.get(backend, FOLD_LIMITS[FOLD_OPENFOLD2])
    cleaned = "".join(sequence.split()).upper()
    if not cleaned:
        raise ValueError("Sequence is empty.")
    if len(cleaned) > max_length:
        raise ValueError(
            f"Sequence is {len(cleaned)} characters; {backend} accepts at most "
            f"{max_length}."
        )
    bad = sorted(set(cleaned) - alphabet)
    if bad:
        raise ValueError(
            f"Sequence contains characters outside the documented {backend} "
            f"alphabet: {bad}"
        )
    return cleaned


def parse_openfold2_response(payload: Any) -> tuple[str, float | None, dict[str, Any]]:
    """Extract PDB text and the reported confidence from an OpenFold2 response.

    Documented shape::

        {"structures_in_ranked_order": [
            {"structure": "<pdb text>", "format": "pdb", "confidence": 0.0, ...}],
         "of2_nim_handled_error_message": "no-handled-error"}

    The service reports some failures in-band with HTTP 200, so the handled
    error field is checked before anything else.
    """
    if not isinstance(payload, Mapping):
        raise BioNeMoError(
            f"Unexpected OpenFold2 response type: {type(payload).__name__}"
        )

    keys = _top_level_keys(payload)

    handled = payload.get("of2_nim_handled_error_message")
    if isinstance(handled, str) and handled and handled != "no-handled-error":
        raise BioNeMoError(f"OpenFold2 reported an error: {handled}")

    ranked = payload.get("structures_in_ranked_order")
    if isinstance(ranked, Sequence) and not isinstance(ranked, (str, bytes)) and ranked:
        first = ranked[0]
        if isinstance(first, Mapping):
            structure = first.get("structure")
            if isinstance(structure, str) and "ATOM" in structure:
                confidence = first.get("confidence")
                confidence = (
                    float(confidence)
                    if isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool)
                    else None
                )
                return structure, confidence, {
                    "variant": "structures_in_ranked_order[0].structure",
                    "keys": keys,
                    "format": first.get("format"),
                    "n_structures": len(ranked),
                }
        if isinstance(first, str) and "ATOM" in first:
            return first, None, {
                "variant": "structures_in_ranked_order[0]", "keys": keys
            }

    # Fall back to the ESMFold-style shapes, in case the service is swapped out
    # behind the same configured path.
    pdb, raw_keys = parse_esmfold_response(payload)
    return pdb, None, {**raw_keys, "variant": f"fallback:{raw_keys.get('variant')}"}


def _bfactors_from_pdb(pdb_text: str) -> list[float]:
    """Per-residue confidence from the B-factor column of CA atoms.

    Folding models write per-residue confidence (pLDDT) into the B-factor
    column, so one value per residue means reading it off the alpha carbons.
    Columns are fixed-width per the PDB spec: 61-66 is the B-factor, 13-16 the
    atom name.
    """
    values: list[float] = []
    for line in pdb_text.splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[12:16].strip() != "CA":
            continue
        try:
            values.append(float(line[60:66]))
        except ValueError:
            continue
    return values


def _bfactors_from_mmcif(text: str) -> list[float]:
    """Per-residue confidence from an mmCIF ``_atom_site`` loop.

    mmCIF is a tagged loop format, not fixed-width: the loop header names its
    columns in order, so we look up the indices we need rather than slicing at
    fixed offsets. ``B_iso_or_equiv`` is where folding models put pLDDT, and it
    is also the field 3Dmol.js reads for ``prop: 'b'`` colouring, so the viewer
    and these numbers agree by construction.
    """
    columns: list[str] = []
    values: list[float] = []
    state = "scan"
    i_atom = i_b = -1

    for raw in text.splitlines():
        line = raw.strip()

        if state == "scan":
            if line.startswith("_atom_site."):
                columns = [line.split(".", 1)[1].split()[0]]
                state = "header"
            continue

        if state == "header":
            if line.startswith("_atom_site."):
                columns.append(line.split(".", 1)[1].split()[0])
                continue
            if "label_atom_id" not in columns or "B_iso_or_equiv" not in columns:
                return []
            i_atom = columns.index("label_atom_id")
            i_b = columns.index("B_iso_or_equiv")
            state = "rows"
            # Fall through: this line is already the first data row.

        if state == "rows":
            # Any tag, comment or blank ends the loop.
            if not line or line[0] in "#_" or line.startswith(("loop_", "data_")):
                break
            fields = line.split()
            if len(fields) <= max(i_atom, i_b):
                continue
            if fields[i_atom].strip("\"'") != "CA":
                continue
            try:
                values.append(float(fields[i_b]))
            except ValueError:
                continue

    return values


def extract_bfactors(text: str, structure_format: str = "pdb") -> list[float]:
    """Per-residue confidence, from either PDB records or an mmCIF loop."""
    if structure_format.lower() in ("mmcif", "cif"):
        return _bfactors_from_mmcif(text)
    return _bfactors_from_pdb(text)


def parse_boltz2_response(
    payload: Any,
) -> tuple[str, str, float | None, dict[str, Any], dict[str, Any]]:
    """Pull the structure, its format, confidence and affinities out of Boltz-2.

    Schema verified against the published OpenAPI spec and NVIDIA's own
    snippet on build.nvidia.com/mit/boltz2:

    * ``structures``: ``[{structure, format, name, source}]``, ``format`` a
      const ``"mmcif"``.
    * ``confidence_scores``: ``[float]``, one per returned structure.
    * ``affinities``: ``{ligand_id: {affinity_pred_value, ...}}`` where
      ``affinity_pred_value`` is predicted log(IC50).

    Returns ``(structure_text, format, confidence, affinities, raw_keys)``.
    """
    if isinstance(payload, str):
        return payload, "pdb", None, {}, {"fold_variant": "bare_string"}
    if not isinstance(payload, Mapping):
        raise BioNeMoError(
            f"Boltz-2 returned {type(payload).__name__}, not an object."
        )

    structures = payload.get("structures")
    if not isinstance(structures, list) or not structures:
        raise BioNeMoError(
            "Boltz-2 response has no 'structures' array. "
            f"Keys present: {sorted(payload)}"
        )
    first = structures[0]
    if not isinstance(first, Mapping):
        raise BioNeMoError("Boltz-2 'structures[0]' is not an object.")
    text = first.get("structure")
    if not isinstance(text, str) or not text.strip():
        raise BioNeMoError("Boltz-2 'structures[0].structure' is empty.")

    # The spec pins this to "mmcif", but trust the response over the spec.
    fmt = first.get("format")
    fmt = fmt.lower() if isinstance(fmt, str) and fmt.strip() else "mmcif"

    confidence: float | None = None
    scores = payload.get("confidence_scores")
    if isinstance(scores, list) and scores:
        try:
            confidence = float(scores[0])
        except (TypeError, ValueError):
            confidence = None

    affinities = payload.get("affinities")
    affinities = dict(affinities) if isinstance(affinities, Mapping) else {}

    raw_keys = {
        "fold_variant": "structures[0].structure",
        "structure_format": fmt,
        "n_structures": len(structures),
        "confidence_scores": scores if isinstance(scores, list) else None,
        "ptm_scores": payload.get("ptm_scores"),
        "affinity_ligands": sorted(affinities),
        "response_keys": sorted(payload),
    }
    return text, fmt, confidence, affinities, raw_keys


def boltz2_payload(sequence: str, settings: Settings) -> dict[str, Any]:
    """Build a Boltz-2 request body. Field names are from its published schema.

    Boltz-2 takes an MSA per polymer. NVIDIA's own example passes the query
    sequence as a single-row a3m alignment, which is the no-MSA-search path, so
    that is what we send -- single-sequence mode, explicitly rather than by
    omission.
    """
    polymer: dict[str, Any] = {
        "id": "A",
        "molecule_type": "protein",
        "sequence": sequence,
        "msa": {
            "uniref90": {
                "a3m": {"alignment": f">query\n{sequence}", "format": "a3m"}
            }
        },
    }
    body: dict[str, Any] = {
        "polymers": [polymer],
        "recycling_steps": settings.boltz2_recycling_steps,
        "sampling_steps": settings.boltz2_sampling_steps,
        "diffusion_samples": settings.boltz2_diffusion_samples,
        "step_scale": settings.boltz2_step_scale,
        "without_potentials": settings.boltz2_without_potentials,
    }
    if settings.boltz2_predict_affinity:
        # Affinity is computed between one ligand and the rest of the system,
        # so the seed is co-folded with the target.
        body["ligands"] = [
            {
                "id": "L1",
                "smiles": cfg.SEED_SMILES[cfg.CRYSTAL_LIGAND_SEED],
                "predict_affinity": True,
            }
        ]
    return body


def fold(
    sequence: str,
    settings: Settings,
    *,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> FoldResult:
    """Predict a structure with the configured folding backend. Stateless.

    Defaults to Boltz-2. Hosted ESMFold was retired on 2026-08-24 (404), and
    hosted OpenFold2 currently faults server-side with a CUDA error on every
    request, including in NVIDIA's own playground. Both remain selectable.

    Boltz-2 returns mmCIF rather than PDB records, which the rest of the code
    carries through as :attr:`FoldResult.structure_format`.
    """
    backend = settings.fold_backend
    cleaned = validate_sequence(sequence, backend)
    reported: float | None = None
    fmt = "pdb"
    affinities: dict[str, Any] = {}

    if backend == FOLD_BOLTZ2:
        payload, elapsed = invoke(
            settings.boltz2_url,
            boltz2_payload(cleaned, settings),
            settings,
            session=session,
            sleep=sleep,
        )
        pdb, fmt, reported, affinities, raw_keys = parse_boltz2_response(payload)
    elif backend == FOLD_ESMFOLD:
        payload, elapsed = invoke(
            settings.esmfold_url, {"sequence": cleaned}, settings,
            session=session, sleep=sleep,
        )
        pdb, raw_keys = parse_esmfold_response(payload)
    else:
        body: dict[str, Any] = {"sequence": cleaned}
        if settings.openfold2_models:
            body["selected_models"] = list(settings.openfold2_models)
        if settings.openfold2_relax:
            body["relax_prediction"] = True
        payload, elapsed = invoke(
            settings.openfold2_url, body, settings, session=session, sleep=sleep,
        )
        pdb, reported, raw_keys = parse_openfold2_response(payload)

    confidences = extract_bfactors(pdb, fmt)
    mean_conf = sum(confidences) / len(confidences) if confidences else 0.0
    raw_keys = {
        **raw_keys,
        "backend": backend,
        "sequence_length": len(cleaned),
        "reported_confidence": reported,
        "structure_format": fmt,
    }
    return FoldResult(
        pdb=pdb,
        per_residue_confidence=confidences,
        mean_confidence=mean_conf,
        elapsed_s=elapsed,
        reported_confidence=reported,
        structure_format=fmt,
        affinities=affinities,
        raw_keys=raw_keys,
    )


def molmim_payload(
    smiles: str, settings: Settings, *, num_molecules: int | None = None
) -> dict[str, Any]:
    """Build a MolMIM request body, honouring its undocumented invariant.

    MolMIM asserts ``num_samples <= popsize`` server-side -- that is,
    ``num_molecules`` must not exceed ``particles``. Violating it returns an
    HTTP 500 wrapping an upstream 400 and a Python ``AssertionError``, with the
    real cause buried in a Triton traceback. The published schema documents the
    two ranges independently (``num_molecules`` 1-100, ``particles`` 2-1000)
    and never mentions the relationship, so it is enforced here: ``particles``
    is raised to at least ``num_molecules`` rather than sent as configured.

    CMA-ES samples from a population, so a population smaller than the number
    of molecules asked for could not produce distinct results anyway.
    """
    wanted = int(num_molecules or settings.molmim_num_molecules)
    body: dict[str, Any] = {
        "smi": smiles,
        "algorithm": settings.molmim_algorithm,
        "num_molecules": wanted,
        "property_name": settings.molmim_property,
        "minimize": bool(settings.molmim_minimize),
        "min_similarity": float(settings.molmim_min_similarity),
        "particles": max(int(settings.molmim_particles), wanted),
        "iterations": int(settings.molmim_iterations),
    }
    if settings.molmim_algorithm.lower() == "none":
        # scaled_radius only applies to plain random sampling.
        body["scaled_radius"] = float(settings.molmim_scaled_radius)
    return body


def generate_molecules(
    smiles: str,
    settings: Settings,
    *,
    num_molecules: int | None = None,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> GenerateResult:
    """Generate analogs around ``smiles`` with hosted MolMIM. Stateless.

    Field names and ranges are the verified hosted request schema.
    """
    body = molmim_payload(smiles, settings, num_molecules=num_molecules)

    payload, elapsed = invoke(
        settings.molmim_url, body, settings, session=session, sleep=sleep
    )
    molecules, score_type, raw_keys = parse_molmim_response(payload)
    return GenerateResult(
        molecules=molecules,
        score_type=score_type,
        elapsed_s=elapsed,
        raw_keys=raw_keys,
    )


def dock(
    protein_pdb: str,
    ligand_text: str,
    settings: Settings,
    *,
    ligand_file_type: str = "sdf",
    num_poses: int | None = None,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> DockResult:
    """Dock one ligand into one receptor with hosted DiffDock. Stateless.

    ``protein_pdb`` should already be reduced to ATOM records (see
    :func:`structure_utils.atom_records_only`), which is what the published
    example does and which also strips crystal ligands and waters.
    """
    if ligand_file_type not in {"sdf", "mol2", "txt"}:
        raise ValueError(
            f"ligand_file_type must be sdf, mol2 or txt; got {ligand_file_type!r}"
        )
    body = {
        "protein": protein_pdb,
        "ligand": ligand_text,
        "ligand_file_type": ligand_file_type,
        "num_poses": int(num_poses or settings.dock_num_poses),
        "time_divisions": int(settings.dock_time_divisions),
        "steps": int(settings.dock_steps),
        "save_trajectory": False,
        "is_staged": False,
    }
    payload, elapsed = invoke(
        settings.diffdock_url, body, settings, session=session, sleep=sleep
    )
    poses, confidences, status, raw_keys = parse_diffdock_response(payload)
    return DockResult(
        poses=poses,
        confidences=confidences,
        elapsed_s=elapsed,
        status=status,
        raw_keys=raw_keys,
    )
