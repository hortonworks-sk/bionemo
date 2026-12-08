"""Optional Iceberg sink via a Cloudera AI Spark data connection.

Entirely optional and entirely self-contained: if ``CDW_CONNECTION_NAME`` is
unset, or the ``cml`` library is unavailable because we are not running on CAI,
:func:`write_hits` reports a skip instead of raising. The demo must work on a
laptop with no Cloudera platform in sight.

``cml.data_v1`` is imported inside the function for the same reason.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from config import Settings

logger = logging.getLogger(__name__)

#: Columns dropped before writing: pose SDFs and per-pose confidence lists are
#: large and nested, and belong in the parquet cache rather than a warehouse
#: table meant for querying.
NESTED_COLUMNS = ("pose_sdfs", "all_confidences")


@dataclass(frozen=True)
class IcebergStatus:
    """Outcome of an attempted Iceberg write."""

    attempted: bool
    ok: bool
    message: str
    table: str | None = None
    rows: int = 0

    @property
    def skipped(self) -> bool:
        return not self.attempted


def table_frame(hits: pd.DataFrame) -> pd.DataFrame:
    """Flatten the hits table into warehouse-friendly columns."""
    df = hits.copy()
    if "all_confidences" in df.columns:
        df["n_poses_kept"] = df["all_confidences"].apply(
            lambda v: len(v) if hasattr(v, "__len__") else 0
        )
    for column in NESTED_COLUMNS:
        if column in df.columns:
            df = df.drop(columns=[column])
    return df


def write_hits(
    hits: pd.DataFrame,
    settings: Settings,
    mode: str = "append",
) -> IcebergStatus:
    """Write the ranked hits to an Iceberg table, or skip cleanly.

    Returns an :class:`IcebergStatus` in every case, including failure, so the
    app can show a status line without the pipeline ever breaking because an
    optional sink is misconfigured.
    """
    if not settings.iceberg_configured:
        return IcebergStatus(
            attempted=False,
            ok=False,
            message="CDW_CONNECTION_NAME is not set; Iceberg write skipped.",
        )

    if hits is None or hits.empty:
        return IcebergStatus(
            attempted=False,
            ok=False,
            message="No ranked hits to write.",
            table=settings.iceberg_table,
        )

    try:
        import cml.data_v1 as cmldata  # type: ignore[import-not-found]
    except Exception as exc:
        return IcebergStatus(
            attempted=False,
            ok=False,
            message=(
                "cml.data_v1 is unavailable, so this is not a CAI session with a "
                f"data connection; Iceberg write skipped ({exc})."
            ),
            table=settings.iceberg_table,
        )

    df = table_frame(hits)

    try:
        connection = cmldata.get_connection(settings.cdw_connection_name)
        spark = connection.get_spark_session()
        spark_df = spark.createDataFrame(df)

        writer = spark_df.writeTo(settings.iceberg_table).using("iceberg")
        if mode == "overwrite":
            writer.createOrReplace()
        else:
            try:
                writer.append()
            except Exception:
                # First run: the table does not exist yet.
                writer.create()
    except Exception as exc:
        logger.exception("Iceberg write failed")
        return IcebergStatus(
            attempted=True,
            ok=False,
            message=f"Iceberg write failed: {exc}",
            table=settings.iceberg_table,
            rows=len(df),
        )

    return IcebergStatus(
        attempted=True,
        ok=True,
        message=f"Wrote {len(df)} rows to {settings.iceberg_table} ({mode}).",
        table=settings.iceberg_table,
        rows=len(df),
    )
