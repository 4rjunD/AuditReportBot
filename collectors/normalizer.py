"""NexFlow Audit — normalizer that merges CSV rows with deep GitHub API data.

Takes per-company CSV data (from Rishi's outreach spreadsheet) and deep GitHub
API payloads (from ``github_deep.py``) and produces unified dicts ready for
the analysis and scoring pipeline.
"""

from __future__ import annotations

import logging
import statistics
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Number of trailing weeks to include in the weekly-merges timeline.
_WEEKLY_MERGES_WEEKS = 12

# CSV fields that are passed through verbatim.
_CSV_PASSTHROUGH_FIELDS: list[str] = [
    "company_name",
    "github_org",
    "github_url",
    "total_contributors",
    "total_commits_90d",
    "prs_merged_90d",
    "avg_pr_open_days",
    "stale_prs",
    "top_contributor_pct",
    "velocity_change_pct",
    "repos_active",
    "insight_1",
    "insight_2",
]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------


def _parse_iso(value: Any) -> Optional[datetime]:
    """Parse an ISO 8601 timestamp string (as returned by the GitHub API).

    Handles both ``2024-03-15T10:30:00Z`` and ``2024-03-15T10:30:00+00:00``
    formats.  Returns ``None`` for any unparseable or missing value without
    raising.
    """
    if not value or not isinstance(value, str):
        return None
    try:
        # Python 3.11+ handles the trailing "Z" natively; older versions need
        # the manual replacement.
        cleaned = value.replace("Z", "+00:00")
        return datetime.fromisoformat(cleaned)
    except (ValueError, TypeError):
        logger.warning("Could not parse ISO date: %r", value)
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce *value* to ``float``, returning *default* on failure."""
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    """Coerce *value* to ``int``, returning *default* on failure."""
    if value is None:
        return default
    try:
        return int(value)
    except (ValueError, TypeError):
        return default


def _week_start_iso(dt: datetime) -> str:
    """Return the ISO-formatted Monday 00:00 UTC for the week containing *dt*."""
    monday = dt - timedelta(days=dt.weekday())
    return monday.replace(hour=0, minute=0, second=0, microsecond=0).strftime(
        "%Y-%m-%dT00:00:00Z"
    )


def _has_real_data(deep_data: dict) -> bool:
    """Return ``True`` if *deep_data* contains at least some usable payload."""
    if not deep_data:
        return False
    repos = deep_data.get("repos")
    if repos and len(repos) > 0:
        return True
    # Even without repos, check if any pulls/commits were fetched.
    for key in ("pulls", "commits", "contributor_stats"):
        section = deep_data.get(key)
        if section and any(v for v in section.values()):
            return True
    return False


# ---------------------------------------------------------------------------
# PR detail extraction
# ---------------------------------------------------------------------------


def _extract_pr_details(deep_data: dict) -> list[dict]:
    """Build a flat list of PR detail dicts from deep_data pulls + reviews."""
    pulls_by_repo: dict = deep_data.get("pulls", {})
    reviews_by_repo: dict = deep_data.get("reviews", {})
    details: list[dict] = []

    for repo_name, pr_list in pulls_by_repo.items():
        if not pr_list:
            continue
        repo_reviews = reviews_by_repo.get(repo_name, {})

        for pr in pr_list:
            pr_number = pr.get("number")
            pr_reviews: list[dict] = repo_reviews.get(pr_number, [])
            # Also try string key — API data may serialize keys either way.
            if not pr_reviews:
                pr_reviews = repo_reviews.get(str(pr_number), [])

            # Unique reviewer logins.
            reviewer_logins: list[str] = list(
                {
                    r.get("user", {}).get("login", "unknown")
                    for r in pr_reviews
                    if r.get("user")
                }
            )

            # Earliest review timestamp.
            review_dates = [
                _parse_iso(r.get("submitted_at")) for r in pr_reviews
            ]
            review_dates = [d for d in review_dates if d is not None]
            first_review_at: Optional[str] = None
            if review_dates:
                first_review_at = min(review_dates).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )

            # Count review cycles where changes were requested.
            cycles = sum(
                1
                for r in pr_reviews
                if r.get("state") == "CHANGES_REQUESTED"
            )

            user = pr.get("user") or {}
            details.append(
                {
                    "repo": repo_name,
                    "number": pr_number,
                    "title": pr.get("title"),
                    "author": user.get("login"),
                    "created_at": pr.get("created_at"),
                    "merged_at": pr.get("merged_at"),
                    "closed_at": pr.get("closed_at"),
                    "state": pr.get("state"),
                    "reviewers": reviewer_logins,
                    "review_count": len(pr_reviews),
                    "first_review_at": first_review_at,
                    "cycles": cycles,
                }
            )

    return details


# ---------------------------------------------------------------------------
# Contributor breakdown
# ---------------------------------------------------------------------------


def _extract_contributor_breakdown(deep_data: dict) -> list[dict]:
    """Aggregate contributor stats across all repos.

    Each GitHub ``contributor_stats`` entry has ``author``, ``total``, and
    ``weeks`` (list of {w, a, d, c}).  We merge by login.
    """
    stats_by_repo: dict = deep_data.get("contributor_stats", {})
    merged: dict[str, dict] = {}

    for repo_name, contributors in stats_by_repo.items():
        if not contributors:
            continue
        for entry in contributors:
            author = entry.get("author") or {}
            login = author.get("login")
            if not login:
                continue

            if login not in merged:
                merged[login] = {
                    "login": login,
                    "total_commits": 0,
                    "weekly_commits": [],
                    "repos": [],
                }

            merged[login]["total_commits"] += _safe_int(entry.get("total"))
            merged[login]["repos"].append(repo_name)

            # Accumulate weekly commit counts (c = commits that week).
            weeks = entry.get("weeks") or []
            for week_entry in weeks:
                merged[login]["weekly_commits"].append(
                    _safe_int(week_entry.get("c"))
                )

    # Deduplicate repo lists.
    for info in merged.values():
        info["repos"] = sorted(set(info["repos"]))

    return sorted(merged.values(), key=lambda c: c["total_commits"], reverse=True)


# ---------------------------------------------------------------------------
# Repo stats
# ---------------------------------------------------------------------------


def _compute_median_cycle_time(prs: list[dict]) -> Optional[float]:
    """Median time in days from PR creation to merge for merged PRs."""
    durations: list[float] = []
    for pr in prs:
        created = _parse_iso(pr.get("created_at"))
        merged = _parse_iso(pr.get("merged_at"))
        if created and merged:
            delta = (merged - created).total_seconds() / 86400.0
            if delta >= 0:
                durations.append(delta)
    if not durations:
        return None
    return round(statistics.median(durations), 2)


def _compute_repo_top_contributor_pct(
    contributors: list[dict],
) -> tuple[Optional[float], Optional[str]]:
    """Percentage of total commits authored by the top contributor in a repo.

    Returns a tuple of ``(percentage, login)`` so callers can identify *who*
    the top contributor is.
    """
    if not contributors:
        return None, None
    totals = [_safe_int(c.get("total")) for c in contributors]
    grand_total = sum(totals)
    if grand_total == 0:
        return None, None
    max_idx = totals.index(max(totals))
    top_author = contributors[max_idx].get("author") or {}
    top_login = top_author.get("login")
    return round(max(totals) / grand_total * 100, 1), top_login


def _extract_repo_stats(deep_data: dict) -> list[dict]:
    """Build per-repo summary stats."""
    repos: list[dict] = deep_data.get("repos", [])
    pulls_by_repo: dict = deep_data.get("pulls", {})
    stats_by_repo: dict = deep_data.get("contributor_stats", {})
    result: list[dict] = []

    for repo in repos:
        name = repo.get("name", "")
        repo_prs = pulls_by_repo.get(name, [])
        repo_contributors = stats_by_repo.get(name, [])

        top_pct, top_login = _compute_repo_top_contributor_pct(
            repo_contributors
        )

        result.append(
            {
                "name": name,
                "language": repo.get("language"),
                "stars": _safe_int(repo.get("stargazers_count")),
                "last_push": repo.get("pushed_at"),
                "open_issues": _safe_int(repo.get("open_issues_count")),
                "pr_count": len(repo_prs),
                "median_cycle_time": _compute_median_cycle_time(repo_prs),
                "top_contributor_pct": top_pct,
                "top_contributor_login": top_login,
            }
        )

    return result


# ---------------------------------------------------------------------------
# Weekly merge timeline
# ---------------------------------------------------------------------------


def _extract_weekly_merges(pr_details: list[dict]) -> list[dict]:
    """Count merged PRs per ISO-week for the most recent ``_WEEKLY_MERGES_WEEKS`` weeks."""
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(weeks=_WEEKLY_MERGES_WEEKS)

    week_counts: dict[str, int] = defaultdict(int)

    for pr in pr_details:
        merged_at = _parse_iso(pr.get("merged_at"))
        if merged_at is None or merged_at < cutoff:
            continue
        week_key = _week_start_iso(merged_at)
        week_counts[week_key] += 1

    # Build a complete list of the last N weeks so there are no gaps.
    timeline: list[dict] = []
    week_cursor = cutoff - timedelta(days=cutoff.weekday())  # snap to Monday
    week_cursor = week_cursor.replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    for _ in range(_WEEKLY_MERGES_WEEKS):
        key = week_cursor.strftime("%Y-%m-%dT00:00:00Z")
        timeline.append({"week_start": key, "count": week_counts.get(key, 0)})
        week_cursor += timedelta(weeks=1)

    return timeline


# ---------------------------------------------------------------------------
# Code-frequency (additions / deletions)
# ---------------------------------------------------------------------------


def _extract_weekly_additions(deep_data: dict) -> list[dict]:
    """Flatten ``code_frequency`` data into ``{week_start, additions, deletions}``."""
    code_freq: dict = deep_data.get("code_frequency", {})
    merged: dict[int, dict] = defaultdict(lambda: {"additions": 0, "deletions": 0})

    for _repo_name, weekly_entries in code_freq.items():
        if not weekly_entries:
            continue
        for entry in weekly_entries:
            if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                continue
            week_ts, additions, deletions = entry[0], entry[1], entry[2]
            merged[week_ts]["additions"] += _safe_int(additions)
            # GitHub reports deletions as negative numbers.
            merged[week_ts]["deletions"] += abs(_safe_int(deletions))

    result: list[dict] = []
    for week_ts in sorted(merged):
        dt = datetime.fromtimestamp(week_ts, tz=timezone.utc)
        result.append(
            {
                "week_start": dt.strftime("%Y-%m-%dT00:00:00Z"),
                "additions": merged[week_ts]["additions"],
                "deletions": merged[week_ts]["deletions"],
            }
        )

    return result


# ---------------------------------------------------------------------------
# Commit-time heatmap
# ---------------------------------------------------------------------------


def _extract_commit_time_distributions(
    deep_data: dict,
) -> tuple[dict[int, int], dict[int, int]]:
    """Return ``(commit_by_day, commit_by_hour)`` from raw commit data.

    ``commit_by_day`` maps weekday (Monday=0 .. Sunday=6) to count.
    ``commit_by_hour`` maps hour (0..23 UTC) to count.
    """
    by_day: dict[int, int] = {d: 0 for d in range(7)}
    by_hour: dict[int, int] = {h: 0 for h in range(24)}

    commits_by_repo: dict = deep_data.get("commits", {})

    for _repo_name, commit_list in commits_by_repo.items():
        if not commit_list:
            continue
        for commit_entry in commit_list:
            # GitHub commit objects nest author info under commit.author.date
            commit_obj = commit_entry.get("commit", {})
            author_info = commit_obj.get("author") or commit_obj.get("committer") or {}
            date_str = author_info.get("date")
            dt = _parse_iso(date_str)
            if dt is None:
                continue
            by_day[dt.weekday()] += 1
            by_hour[dt.hour] += 1

    return by_day, by_hour


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def normalize(csv_row: dict, deep_data: dict) -> dict:
    """Merge a single company's CSV row with its deep GitHub API data.

    Parameters
    ----------
    csv_row:
        One row dict from :func:`collectors.csv_loader.load_csv`.  All
        original fields are preserved verbatim.
    deep_data:
        The dict returned by ``github_deep.py`` containing ``repos``,
        ``pulls``, ``reviews``, ``contributor_stats``, ``commits``,
        ``commit_activity``, and ``code_frequency``.

    Returns
    -------
    dict
        A unified dict suitable for the scoring / analysis pipeline.
    """
    company = csv_row.get("company_name", "<unknown>")
    logger.info("Normalizing data for %s", company)

    # Start with all CSV fields.
    result: dict[str, Any] = {}
    for field in _CSV_PASSTHROUGH_FIELDS:
        result[field] = csv_row.get(field)

    # Also carry over any extra CSV fields not in our explicit list.
    for key, value in csv_row.items():
        if key not in result:
            result[key] = value

    deep_available = _has_real_data(deep_data)
    result["deep_data_available"] = deep_available

    if not deep_available:
        logger.warning(
            "No usable deep API data for %s — returning CSV-only record.",
            company,
        )
        result["pr_details"] = []
        result["contributor_breakdown"] = []
        result["repo_stats"] = []
        result["weekly_merges"] = []
        result["weekly_additions"] = []
        result["commit_by_day"] = {d: 0 for d in range(7)}
        result["commit_by_hour"] = {h: 0 for h in range(24)}
        return result

    # Extract deep fields.
    pr_details = _extract_pr_details(deep_data)
    result["pr_details"] = pr_details
    result["contributor_breakdown"] = _extract_contributor_breakdown(deep_data)
    result["repo_stats"] = _extract_repo_stats(deep_data)
    result["weekly_merges"] = _extract_weekly_merges(pr_details)
    result["weekly_additions"] = _extract_weekly_additions(deep_data)

    commit_by_day, commit_by_hour = _extract_commit_time_distributions(deep_data)
    result["commit_by_day"] = commit_by_day
    result["commit_by_hour"] = commit_by_hour

    logger.info(
        "Normalized %s: %d PRs, %d contributors, %d repos",
        company,
        len(pr_details),
        len(result["contributor_breakdown"]),
        len(result["repo_stats"]),
    )

    return result


def normalize_partial(csv_row: dict) -> dict:
    """Return a CSV-only record when deep API fetch failed for a company.

    The returned dict has the same shape as :func:`normalize` output but
    with ``deep_data_available=False`` and empty collections for all
    deep-data fields.

    Parameters
    ----------
    csv_row:
        One row dict from :func:`collectors.csv_loader.load_csv`.

    Returns
    -------
    dict
        Unified dict with CSV fields only; deep fields are empty defaults.
    """
    return normalize(csv_row, {})
