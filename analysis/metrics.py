"""NexFlow Audit — engineering metrics computation.

Computes all 6 categories of engineering metrics from normalized data
produced by the normalizer.  Each ``compute_*`` function receives the merged
dict and returns a flat dict of metric values suitable for scoring, charting,
and narrative generation.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_dt(value: Any) -> datetime | None:
    """Best-effort ISO-8601 datetime parse.  Returns *None* on failure."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    try:
        # Handle both 'Z' suffix and '+00:00' offset forms.
        text = str(value).replace("Z", "+00:00")
        return datetime.fromisoformat(text)
    except (ValueError, TypeError):
        logger.debug("Could not parse datetime: %s", value)
        return None


def _hours_between(start: Any, end: Any) -> float | None:
    """Return hours between two datetime-like values, or *None*."""
    s, e = _parse_dt(start), _parse_dt(end)
    if s is None or e is None:
        return None
    delta = (e - s).total_seconds() / 3600.0
    return delta if delta >= 0 else None


def _days_between(start: Any, end: Any) -> float | None:
    """Return days between two datetime-like values, or *None*."""
    hours = _hours_between(start, end)
    return hours / 24.0 if hours is not None else None


def _safe_median(values: list[float]) -> float:
    """Median that returns 0.0 for empty input."""
    if not values:
        return 0.0
    return float(np.median(values))


def _safe_mean(values: list[float]) -> float:
    """Mean that returns 0.0 for empty input."""
    if not values:
        return 0.0
    return float(np.mean(values))


def _safe_percentile(values: list[float], pct: float) -> float:
    """Percentile that returns 0.0 for empty input."""
    if not values:
        return 0.0
    return float(np.percentile(values, pct))


def _gini(values: list[float]) -> float:
    """Compute the Gini coefficient for a list of non-negative values."""
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    if n == 0 or sum(sorted_vals) == 0:
        return 0.0
    index = np.arange(1, n + 1)
    total = np.sum(sorted_vals)
    return float(
        (2 * np.sum(index * sorted_vals) - (n + 1) * total) / (n * total)
    )


# ---------------------------------------------------------------------------
# 1. PR Pipeline
# ---------------------------------------------------------------------------


def compute_pr_pipeline(data: dict) -> dict:
    """Compute pull-request pipeline metrics.

    Sources: ``data["pr_details"]``, ``data["stale_prs"]``.
    """
    prs: list[dict] = data.get("pr_details") or []
    logger.info("Computing PR pipeline metrics over %d PRs.", len(prs))

    # --- time to first review ---
    ttfr_hours: list[float] = []
    for pr in prs:
        h = _hours_between(pr.get("created_at"), pr.get("first_review_at"))
        if h is not None:
            ttfr_hours.append(h)

    # --- review to merge (last approval -> merged_at) ---
    review_to_merge: list[float] = []
    for pr in prs:
        if pr.get("merged_at") is None:
            continue
        # Use last_approval_at if present, otherwise fall back to first_review_at
        approval = pr.get("last_approval_at") or pr.get("first_review_at")
        h = _hours_between(approval, pr.get("merged_at"))
        if h is not None:
            review_to_merge.append(h)

    # --- cycle time (created_at -> merged_at for merged PRs) ---
    merged_prs = [p for p in prs if p.get("merged_at") is not None]
    cycle_days: list[float] = []
    for pr in merged_prs:
        d = _days_between(pr.get("created_at"), pr.get("merged_at"))
        if d is not None:
            cycle_days.append(d)

    # --- review cycles average (CHANGES_REQUESTED rounds) ---
    review_cycles: list[int] = []
    for pr in merged_prs:
        cycles = pr.get("cycles")
        if cycles is not None:
            review_cycles.append(int(cycles))

    # --- unassigned PRs (open, no reviewers) ---
    open_prs = [p for p in prs if p.get("state") == "open"]
    unassigned = [
        p for p in open_prs
        if not p.get("reviewers")
    ]

    # --- merge rate ---
    closed_not_merged = [
        p for p in prs
        if p.get("state") == "closed" and p.get("merged_at") is None
    ]
    merge_denominator = len(merged_prs) + len(closed_not_merged)
    merge_rate = (
        (len(merged_prs) / merge_denominator * 100.0)
        if merge_denominator > 0
        else 0.0
    )

    # --- stale PRs ---
    stale_prs_value = data.get("stale_prs")
    if stale_prs_value is not None:
        # Could be an int from CSV or a list from API
        if isinstance(stale_prs_value, (int, float)):
            stale_count = int(stale_prs_value)
        elif isinstance(stale_prs_value, list):
            stale_count = len(stale_prs_value)
        else:
            stale_count = 0
    else:
        # Compute: open PRs older than 7 days
        now = datetime.now(timezone.utc)
        stale_count = 0
        for pr in open_prs:
            created = _parse_dt(pr.get("created_at"))
            if created is not None:
                age_days = (now - created).total_seconds() / 86400.0
                if age_days > 7:
                    stale_count += 1

    # --- review wait by repo (for chart) ---
    repo_review_hours: dict[str, list[float]] = {}
    for pr in prs:
        repo = pr.get("repo", "unknown")
        h = _hours_between(pr.get("created_at"), pr.get("first_review_at"))
        if h is not None:
            repo_review_hours.setdefault(repo, []).append(h)
    review_wait_by_repo = {
        repo: float(np.median(hrs))
        for repo, hrs in repo_review_hours.items()
    }

    return {
        "time_to_first_review_hours": round(_safe_median(ttfr_hours), 2),
        "review_to_merge_hours": round(_safe_median(review_to_merge), 2),
        "pr_cycle_time_days": round(_safe_median(cycle_days), 2),
        "pr_cycle_time_p75": round(_safe_percentile(cycle_days, 75), 2),
        "pr_cycle_time_p95": round(_safe_percentile(cycle_days, 95), 2),
        "review_cycles_avg": round(_safe_mean(review_cycles), 2),
        "unassigned_pr_count": len(unassigned),
        "pr_merge_rate_pct": round(merge_rate, 2),
        "stale_prs": stale_count,
        "review_wait_by_repo": review_wait_by_repo,
        "cycle_time_distribution": [round(d, 2) for d in cycle_days],
    }


# ---------------------------------------------------------------------------
# 2. Shipping Velocity
# ---------------------------------------------------------------------------


def compute_shipping_velocity(data: dict) -> dict:
    """Compute shipping velocity metrics.

    Sources: ``data["weekly_merges"]``, ``data["commit_by_day"]``,
    ``data["total_contributors"]``, ``data["velocity_change_pct"]``.
    """
    raw_weekly = data.get("weekly_merges") or []
    # Handle both list[int] and list[dict] formats (normalizer returns dicts)
    weekly_merges: list[int] = []
    for entry in raw_weekly:
        if isinstance(entry, dict):
            weekly_merges.append(int(entry.get("count", 0)))
        else:
            weekly_merges.append(int(entry))
    logger.info(
        "Computing shipping velocity over %d weekly buckets.", len(weekly_merges)
    )

    # Ensure exactly 12 weeks (pad with 0 or truncate)
    padded = (weekly_merges + [0] * 12)[:12]

    # --- velocity trend ---
    csv_trend = data.get("velocity_change_pct")
    if csv_trend is not None:
        velocity_trend = float(csv_trend)
    elif len(padded) >= 2:
        # Simple linear regression: slope as % of mean
        x = np.arange(len(padded), dtype=float)
        y = np.array(padded, dtype=float)
        mean_y = np.mean(y)
        if mean_y > 0:
            # Least-squares slope
            slope = (
                (np.sum(x * y) - len(x) * np.mean(x) * mean_y)
                / (np.sum(x**2) - len(x) * np.mean(x) ** 2)
            )
            # Express as total % change over the window
            velocity_trend = round(float(slope * len(padded) / mean_y * 100), 2)
        else:
            velocity_trend = 0.0
    else:
        velocity_trend = 0.0

    # --- week-over-week variance ---
    wow_variance = float(np.std(padded)) if padded else 0.0

    # --- merges by day of week ---
    commit_by_day: dict = data.get("commit_by_day") or {}
    merges_by_day: dict[int, int] = {}
    for day_idx in range(7):
        merges_by_day[day_idx] = int(commit_by_day.get(day_idx, 0))

    # --- merges per engineer per week ---
    total_contributors = data.get("total_contributors") or 0
    total_weekly = _safe_mean([float(w) for w in padded])
    merges_per_eng = (
        round(total_weekly / total_contributors, 2)
        if total_contributors > 0
        else 0.0
    )

    # --- acceleration classification ---
    if velocity_trend > 5:
        acceleration = "accelerating"
    elif velocity_trend < -5:
        acceleration = "decelerating"
    else:
        acceleration = "stable"

    return {
        "weekly_merge_counts": padded,
        "velocity_trend_pct": round(velocity_trend, 2),
        "week_over_week_variance": round(wow_variance, 2),
        "merges_by_day": merges_by_day,
        "merges_per_engineer_per_week": merges_per_eng,
        "acceleration": acceleration,
    }


# ---------------------------------------------------------------------------
# 3. Contributor Distribution
# ---------------------------------------------------------------------------


def compute_contributor_distribution(data: dict) -> dict:
    """Compute contributor distribution and bus-factor metrics.

    Source: ``data["contributor_breakdown"]`` — a list of dicts with at least
    ``login`` and ``commits`` (total over analysis window), and optionally
    ``weekly_commits`` (list of 12 weekly counts).
    """
    breakdown: list[dict] = data.get("contributor_breakdown") or []

    # Check if contributor data has actual commits (stats API may have timed out)
    total_from_breakdown = sum(c.get("total_commits", 0) for c in breakdown)
    if total_from_breakdown == 0 and data.get("pr_details"):
        # Fall back to PR authorship counts
        from collections import Counter
        pr_authors = Counter()
        for pr in data["pr_details"]:
            author = pr.get("author")
            if author:
                pr_authors[author] += 1
        breakdown = [
            {"login": login, "total_commits": count}
            for login, count in pr_authors.most_common()
        ]

    logger.info(
        "Computing contributor distribution for %d contributors.", len(breakdown)
    )

    if not breakdown:
        return {
            "bus_factor": 0,
            "top1_pct": 0.0,
            "top3_pct": 0.0,
            "top5_pct": 0.0,
            "workload_gini": 0.0,
            "contributor_commits": [],
            "cumulative_pct": [],
            "ramping_up": [],
            "fading_out": [],
        }

    # Sort by commit count descending
    sorted_contribs = sorted(
        breakdown, key=lambda c: c.get("commits", 0), reverse=True
    )
    commit_counts = [c.get("commits", 0) for c in sorted_contribs]
    total = sum(commit_counts)

    # --- percentages ---
    if total > 0:
        pcts = [count / total * 100.0 for count in commit_counts]
    else:
        pcts = [0.0] * len(commit_counts)

    top1_pct = data.get("top_contributor_pct")
    if top1_pct is None:
        top1_pct = pcts[0] if pcts else 0.0
    else:
        top1_pct = float(top1_pct)

    top3_pct = sum(pcts[:3])
    top5_pct = sum(pcts[:5])

    # --- cumulative % for bus factor chart ---
    cumulative: list[float] = []
    running = 0.0
    for p in pcts:
        running += p
        cumulative.append(round(running, 2))

    # --- bus factor: min N where cumulative > 50% ---
    if total == 0:
        # No meaningful commit data (stats API may have timed out)
        bus_factor = 0
    else:
        bus_factor = 0
        for i, cum in enumerate(cumulative):
            if cum > 50.0:
                bus_factor = i + 1
                break
        else:
            # All contributors together don't exceed 50% (unusual) or empty
            bus_factor = len(cumulative) if cumulative else 0

    # --- Gini ---
    gini_val = _gini([float(c) for c in commit_counts])

    # --- contributor commits for bar chart (top 15) ---
    contributor_commits = [
        (c.get("login", "unknown"), c.get("commits", 0))
        for c in sorted_contribs[:15]
    ]

    # --- ramping up / fading out ---
    ramping_up: list[str] = []
    fading_out: list[str] = []
    for c in sorted_contribs:
        weekly = c.get("weekly_commits")
        if not weekly or len(weekly) < 8:
            continue
        first_4 = sum(weekly[:4])
        last_4 = sum(weekly[-4:])
        if first_4 > 0 and last_4 > first_4 * 1.5:
            ramping_up.append(c.get("login", "unknown"))
        elif last_4 > 0 and first_4 > last_4 * 1.5:
            fading_out.append(c.get("login", "unknown"))
        elif first_4 > 0 and last_4 == 0:
            fading_out.append(c.get("login", "unknown"))

    return {
        "bus_factor": bus_factor,
        "top1_pct": round(top1_pct, 2),
        "top3_pct": round(top3_pct, 2),
        "top5_pct": round(top5_pct, 2),
        "workload_gini": round(gini_val, 4),
        "contributor_commits": contributor_commits,
        "cumulative_pct": cumulative,
        "ramping_up": ramping_up,
        "fading_out": fading_out,
    }


# ---------------------------------------------------------------------------
# 4. Bottleneck Detection
# ---------------------------------------------------------------------------


def compute_bottlenecks(data: dict) -> dict:
    """Detect repository-level bottlenecks.

    Sources: ``data["repo_stats"]``, ``data["pr_details"]``.
    """
    repo_stats: list[dict] = data.get("repo_stats") or []
    prs: list[dict] = data.get("pr_details") or []
    logger.info(
        "Computing bottlenecks across %d repos and %d PRs.",
        len(repo_stats),
        len(prs),
    )

    # --- slowest repos by median cycle time ---
    repo_cycle_days: dict[str, list[float]] = {}
    for pr in prs:
        if pr.get("merged_at") is None:
            continue
        d = _days_between(pr.get("created_at"), pr.get("merged_at"))
        if d is not None:
            repo = pr.get("repo", "unknown")
            repo_cycle_days.setdefault(repo, []).append(d)

    repo_median_cycle: dict[str, float] = {
        repo: round(float(np.median(days)), 2)
        for repo, days in repo_cycle_days.items()
    }
    slowest_repos = sorted(
        repo_median_cycle.items(), key=lambda x: x[1], reverse=True
    )

    # --- single-owner repos (top contributor > 50%) ---
    single_owner_repos: list[tuple[str, str, float]] = []
    for rs in repo_stats:
        repo_name = rs.get("repo", rs.get("name", "unknown"))
        top_login = rs.get("top_contributor_login", "unknown")
        top_pct = rs.get("top_contributor_pct", 0)
        if top_pct is not None and float(top_pct) > 50:
            single_owner_repos.append(
                (repo_name, top_login, round(float(top_pct), 2))
            )

    # --- active / dormant ratio ---
    total_repos = len(repo_stats) if repo_stats else 0
    active_repos = sum(
        1 for rs in repo_stats
        if rs.get("commits_30d", 0) and int(rs.get("commits_30d", 0)) > 0
    )
    active_dormant_ratio = (
        round(active_repos / total_repos, 2) if total_repos > 0 else 0.0
    )

    # --- large PR ratio by repo ---
    repo_pr_counts: dict[str, int] = {}
    repo_large_counts: dict[str, int] = {}
    for pr in prs:
        repo = pr.get("repo", "unknown")
        repo_pr_counts[repo] = repo_pr_counts.get(repo, 0) + 1
        additions = pr.get("additions", 0) or 0
        deletions = pr.get("deletions", 0) or 0
        if additions + deletions > 500:
            repo_large_counts[repo] = repo_large_counts.get(repo, 0) + 1

    large_pr_ratio_by_repo: dict[str, float] = {}
    for repo, count in repo_pr_counts.items():
        large = repo_large_counts.get(repo, 0)
        large_pr_ratio_by_repo[repo] = round(large / count, 4) if count > 0 else 0.0

    # --- chart data ---
    repo_bottleneck_chart_data: list[dict] = []
    for repo, median_ct in repo_median_cycle.items():
        volume = repo_pr_counts.get(repo, 0)
        repo_bottleneck_chart_data.append({
            "repo": repo,
            "median_cycle_time": median_ct,
            "pr_volume": volume,
        })
    repo_bottleneck_chart_data.sort(
        key=lambda x: x["median_cycle_time"], reverse=True
    )

    return {
        "slowest_repos": slowest_repos,
        "single_owner_repos": single_owner_repos,
        "active_dormant_ratio": active_dormant_ratio,
        "large_pr_ratio_by_repo": large_pr_ratio_by_repo,
        "repo_bottleneck_chart_data": repo_bottleneck_chart_data,
    }


# ---------------------------------------------------------------------------
# 5. Workload Balance
# ---------------------------------------------------------------------------


def compute_workload_balance(data: dict) -> dict:
    """Compute workload balance and after-hours metrics.

    Sources: ``data["contributor_breakdown"]``, ``data["pr_details"]``,
    ``data["commit_by_hour"]``, ``data["commit_by_day"]``.
    """
    prs: list[dict] = data.get("pr_details") or []
    commit_by_hour: dict = data.get("commit_by_hour") or {}
    commit_by_day: dict = data.get("commit_by_day") or {}
    logger.info("Computing workload balance metrics.")

    # --- review load per person ---
    reviewer_counts: dict[str, int] = {}
    for pr in prs:
        reviewers = pr.get("reviewers") or []
        for login in reviewers:
            reviewer_counts[login] = reviewer_counts.get(login, 0) + 1

    review_load = sorted(
        reviewer_counts.items(), key=lambda x: x[1], reverse=True
    )[:15]

    # --- review concentration ---
    total_reviews = sum(reviewer_counts.values())
    if review_load and total_reviews > 0:
        review_concentration = round(
            review_load[0][1] / total_reviews * 100.0, 2
        )
    else:
        review_concentration = 0.0

    # --- after-hours ratio (outside 9am-6pm) ---
    total_hourly = 0
    after_hours_total = 0
    for hour_key, count in commit_by_hour.items():
        hour = int(hour_key)
        c = int(count)
        total_hourly += c
        if hour < 9 or hour >= 18:
            after_hours_total += c
    after_hours_ratio = (
        round(after_hours_total / total_hourly, 4) if total_hourly > 0 else 0.0
    )

    # --- weekend work % (Sat=5, Sun=6) ---
    total_daily = 0
    weekend_total = 0
    for day_key, count in commit_by_day.items():
        d = int(day_key)
        c = int(count)
        total_daily += c
        if d in (5, 6):
            weekend_total += c
    weekend_work_pct = (
        round(weekend_total / total_daily * 100.0, 2) if total_daily > 0 else 0.0
    )

    return {
        "review_load": review_load,
        "review_concentration": review_concentration,
        "after_hours_ratio": after_hours_ratio,
        "weekend_work_pct": weekend_work_pct,
    }


# ---------------------------------------------------------------------------
# 6. Code Health
# ---------------------------------------------------------------------------


def compute_code_health(data: dict) -> dict:
    """Compute code health metrics.

    Sources: ``data["weekly_additions"]``, ``data["weekly_deletions"]``,
    ``data["pr_details"]``.
    """
    raw_weekly = data.get("weekly_additions") or []
    prs: list[dict] = data.get("pr_details") or []
    logger.info("Computing code health metrics.")

    # Handle both list[int] and list[dict] formats from normalizer
    total_additions = 0
    total_deletions = 0
    if raw_weekly and isinstance(raw_weekly[0], dict):
        for entry in raw_weekly:
            total_additions += int(entry.get("additions", 0))
            total_deletions += int(entry.get("deletions", 0))
    else:
        total_additions = sum(int(x) for x in raw_weekly)
        weekly_deletions = data.get("weekly_deletions") or []
        total_deletions = sum(int(x) for x in weekly_deletions)
    churn_rate = (
        round(total_deletions / total_additions, 4)
        if total_additions > 0
        else 0.0
    )

    # --- avg PR size ---
    pr_sizes: list[int] = []
    for pr in prs:
        additions = pr.get("additions", 0) or 0
        deletions = pr.get("deletions", 0) or 0
        pr_sizes.append(additions + deletions)

    avg_pr_size = round(_safe_mean([float(s) for s in pr_sizes]), 2)

    # --- large PR % ---
    large_count = sum(1 for s in pr_sizes if s > 500)
    large_pr_pct = (
        round(large_count / len(pr_sizes) * 100.0, 2)
        if pr_sizes
        else 0.0
    )

    return {
        "code_churn_rate": churn_rate,
        "avg_pr_size_lines": avg_pr_size,
        "large_pr_pct": large_pr_pct,
    }


# ---------------------------------------------------------------------------
# 7. Combined entry point
# ---------------------------------------------------------------------------


def compute_all(data: dict) -> dict:
    """Run all 6 metric computations and return a combined dict.

    Parameters
    ----------
    data:
        The merged / normalized data dict produced by the normalizer.

    Returns
    -------
    dict
        Keys: ``pr_pipeline``, ``shipping_velocity``,
        ``contributor_distribution``, ``bottleneck_detection``,
        ``workload_balance``, ``code_health``.
    """
    logger.info("Running full metrics computation.")
    return {
        "pr_pipeline": compute_pr_pipeline(data),
        "shipping_velocity": compute_shipping_velocity(data),
        "contributor_distribution": compute_contributor_distribution(data),
        "bottleneck_detection": compute_bottlenecks(data),
        "workload_balance": compute_workload_balance(data),
        "code_health": compute_code_health(data),
    }
