"""NexFlow Audit — CSV loader for Rishi's outreach spreadsheet.

Reads, validates, and filters the outreach CSV so downstream modules receive
clean ``list[dict]`` rows with ``None`` for any missing numeric fields.
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Columns that must be present in every CSV.
REQUIRED_COLUMNS: list[str] = ["company_name", "github_org"]

# Numeric columns that should be coerced to float (missing -> None).
NUMERIC_COLUMNS: list[str] = [
    "total_contributors",
    "total_commits_90d",
    "prs_merged_90d",
    "avg_pr_open_days",
    "stale_prs",
    "top_contributor_pct",
    "velocity_change_pct",
    "repos_active",
]

# Fields checked by ``identify_gaps`` — these are the ones that can be
# back-filled from the GitHub API when they are absent in the CSV.
GAP_FIELDS: list[str] = [
    "prs_merged_90d",
    "avg_pr_open_days",
    "top_contributor_pct",
    "total_contributors",
    "total_commits_90d",
    "stale_prs",
    "velocity_change_pct",
    "repos_active",
]


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------


def load_csv(path: str) -> list[dict]:
    """Read the outreach CSV and return a list of row dicts.

    Parameters
    ----------
    path:
        Filesystem path to the CSV file.

    Returns
    -------
    list[dict]
        One dict per row.  Numeric columns are coerced to ``float`` where
        possible; any NaN / empty value is replaced with ``None``.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If any of the required columns (``company_name``, ``github_org``)
        are missing from the CSV header.
    """
    logger.info("Loading CSV from %s", path)
    df = pd.read_csv(path)

    # --- validate required columns ----------------------------------------
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {', '.join(missing)}"
        )

    # --- coerce numeric columns -------------------------------------------
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- NaN / empty -> None ----------------------------------------------
    df = df.where(df.notna(), other=None)
    # Also catch empty strings that survived the NaN pass.
    df = df.replace({"": None})

    # --- convert to list[dict] --------------------------------------------
    rows: list[dict] = df.to_dict(orient="records")

    # --- warn about rows missing github_org --------------------------------
    for idx, row in enumerate(rows):
        if row.get("github_org") is None:
            company = row.get("company_name", "<unknown>")
            logger.warning(
                "Row %d (%s): missing github_org — this row cannot be "
                "enriched via the GitHub API.",
                idx,
                company,
            )

    logger.info("Loaded %d rows from CSV.", len(rows))
    return rows


def identify_gaps(row: dict) -> list[str]:
    """Return field names that are ``None`` or absent in *row*.

    These fields may need to be fetched from the GitHub API to complete the
    audit data.

    Parameters
    ----------
    row:
        A single row dict as returned by :func:`load_csv`.

    Returns
    -------
    list[str]
        Sorted list of field names whose values are ``None`` or missing.
    """
    return [field for field in GAP_FIELDS if row.get(field) is None]


def filter_rows(
    rows: list[dict],
    company: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[dict]:
    """Filter *rows* by company name and / or row count.

    Parameters
    ----------
    rows:
        Full list of row dicts (typically from :func:`load_csv`).
    company:
        If provided, keep only rows whose ``company_name`` contains this
        substring (case-insensitive partial match).
    limit:
        If provided, return at most this many rows.

    Returns
    -------
    list[dict]
        Filtered (and possibly truncated) list.
    """
    result = rows

    if company is not None:
        needle = company.lower()
        result = [
            r
            for r in result
            if r.get("company_name") is not None
            and needle in r["company_name"].lower()
        ]
        logger.info(
            "Filtered to %d row(s) matching company '%s'.",
            len(result),
            company,
        )

    if limit is not None:
        result = result[:limit]
        logger.info("Truncated to %d row(s).", len(result))

    return result
