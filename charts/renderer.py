"""Chart renderer -- produces 300 DPI PNG charts for NexFlow audit reports.

Eight chart functions plus a ``render_all_charts`` orchestrator that maps
``metrics.compute_all()`` output to individual chart calls.  All figures use
the NexFlow brand palette defined in ``config.COLORS``.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from config import COLORS  # noqa: E402

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global style setup
# ---------------------------------------------------------------------------

def _setup_style() -> None:
    """Apply NexFlow visual defaults to matplotlib rcParams."""
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.2
    plt.rcParams["grid.linestyle"] = "-"
    plt.rcParams["axes.linewidth"] = 0.5
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.titlepad"] = 16
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["text.color"] = COLORS["dark"]
    plt.rcParams["axes.labelcolor"] = COLORS["dark"]
    plt.rcParams["xtick.color"] = COLORS["secondary"]
    plt.rcParams["ytick.color"] = COLORS["secondary"]


_setup_style()

_DPI = 300


# ---------------------------------------------------------------------------
# 1. Weekly merge trend
# ---------------------------------------------------------------------------

def weekly_merge_trend(weekly_counts: list[int], output_path: str) -> str:
    """Line chart of merge counts over 12 weeks with a linear-regression overlay.

    Parameters
    ----------
    weekly_counts:
        Twelve integers representing merge counts for each week.
    output_path:
        Destination PNG file path.

    Returns
    -------
    str
        The *output_path* that was written.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 4))

    weeks = np.arange(1, 13)
    counts = np.array(weekly_counts[:12])

    # Primary line with markers
    ax.plot(weeks, counts, color=COLORS["primary"], marker="o",
            linewidth=2, markersize=6, zorder=3, label="Merges")
    ax.fill_between(weeks, counts, alpha=0.08, color=COLORS["primary"])

    # Linear regression overlay
    coeffs = np.polyfit(weeks, counts, 1)
    trend_line = np.polyval(coeffs, weeks)
    ax.plot(weeks, trend_line, color=COLORS["secondary"], linestyle="--",
            linewidth=1.5, label="Trend", zorder=2)

    ax.set_xticks(weeks)
    ax.set_xticklabels([f"Week {w}" for w in weeks], rotation=45, ha="right")
    ax.set_ylabel("Merges")
    ax.set_title("Weekly Merge Trend (12 Weeks)")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 2. PR cycle-time distribution
# ---------------------------------------------------------------------------

def pr_cycle_time_distribution(
    cycle_times: list[float],
    median_val: float,
    output_path: str,
) -> str:
    """Histogram of PR cycle times with threshold lines.

    Parameters
    ----------
    cycle_times:
        List of cycle-time values in days.
    median_val:
        Pre-computed median cycle time (days).
    output_path:
        Destination PNG file path.

    Returns
    -------
    str
        The *output_path* that was written.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 4))

    data = np.array(cycle_times)

    # Choose 15-20 bins depending on data range
    n_bins = min(20, max(15, int(np.sqrt(len(data)))))
    ax.hist(data, bins=n_bins, color=COLORS["primary"], edgecolor="white",
            linewidth=0.5, alpha=0.85, zorder=3)

    # Median line
    ax.axvline(median_val, color=COLORS["danger"], linestyle="--",
               linewidth=1.5, label=f"Median ({median_val:.1f}d)", zorder=4)

    # Threshold lines
    ax.axvline(1.0, color=COLORS["warning"], linestyle="--", linewidth=1,
               label="1-day threshold", zorder=4)
    ax.axvline(5.0, color=COLORS["warning"], linestyle="--", linewidth=1,
               label="5-day threshold", zorder=4)

    ax.set_xlabel("Days")
    ax.set_ylabel("Number of PRs")
    ax.set_title("PR Cycle Time Distribution")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 3. Review wait time by repository
# ---------------------------------------------------------------------------

def review_wait_by_repo(repo_wait_times: dict, output_path: str) -> str:
    """Horizontal bar chart of review wait hours per repository.

    Bars are colour-coded by severity: red (>24 h), amber (4-24 h), green (<4 h).
    Sorted slowest at top.

    Parameters
    ----------
    repo_wait_times:
        Mapping of ``repo_name -> average_wait_hours``.
    output_path:
        Destination PNG file path.

    Returns
    -------
    str
        The *output_path* that was written.
    """
    _setup_style()

    # Sort slowest to fastest
    sorted_repos = sorted(repo_wait_times.items(), key=lambda x: x[1], reverse=True)
    names = [r[0] for r in sorted_repos]
    hours = [r[1] for r in sorted_repos]

    fig_height = max(4, len(names) * 0.45)
    fig, ax = plt.subplots(figsize=(8, fig_height))

    colors = []
    for h in hours:
        if h > 24:
            colors.append(COLORS["danger"])
        elif h >= 4:
            colors.append(COLORS["warning"])
        else:
            colors.append(COLORS["success"])

    y_pos = np.arange(len(names))
    ax.barh(y_pos, hours, color=colors, edgecolor="white", linewidth=0.5, zorder=3)
    for i, v in enumerate(hours):
        ax.text(v + max(hours) * 0.02, i, f"{v:.1f}", va="center", fontsize=9, color=COLORS["secondary"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Hours to First Review")
    ax.set_title("Review Wait Time by Repository")
    ax.invert_yaxis()  # slowest at top

    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 4. Commits per contributor
# ---------------------------------------------------------------------------

def commits_per_contributor(
    contributors: list[tuple[str, int]],
    output_path: str,
) -> str:
    """Horizontal bar chart of top 15 contributors by commit count.

    The top contributor is highlighted in danger-red if they account for more
    than 50 % of total commits.

    Parameters
    ----------
    contributors:
        List of ``(name, commit_count)`` tuples, sorted descending.
    output_path:
        Destination PNG file path.

    Returns
    -------
    str
        The *output_path* that was written.
    """
    _setup_style()

    top = contributors[:15]
    names = [c[0] for c in top]
    counts = [c[1] for c in top]

    total = sum(c[1] for c in contributors) or 1
    top1_pct = counts[0] / total if counts else 0

    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.45)))

    bar_colors = [COLORS["primary"]] * len(names)
    if top1_pct > 0.50:
        bar_colors[0] = COLORS["danger"]

    y_pos = np.arange(len(names))
    ax.barh(y_pos, counts, color=bar_colors, edgecolor="white",
            linewidth=0.5, zorder=3)
    for i, v in enumerate(counts):
        ax.text(v + max(counts) * 0.02, i, f"{v:d}", va="center", fontsize=9, color=COLORS["secondary"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Commits (90 days)")
    ax.set_title("Commits per Contributor")
    ax.invert_yaxis()

    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 5. Review load chart
# ---------------------------------------------------------------------------

def review_load_chart(
    reviewers: list[tuple[str, int]],
    output_path: str,
) -> str:
    """Horizontal bar chart of top 15 reviewers by review count.

    Parameters
    ----------
    reviewers:
        List of ``(name, review_count)`` tuples, sorted descending.
    output_path:
        Destination PNG file path.

    Returns
    -------
    str
        The *output_path* that was written.
    """
    _setup_style()

    top = reviewers[:15]
    names = [r[0] for r in top]
    counts = [r[1] for r in top]

    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.45)))

    y_pos = np.arange(len(names))
    ax.barh(y_pos, counts, color=COLORS["primary"], edgecolor="white",
            linewidth=0.5, zorder=3)
    for i, v in enumerate(counts):
        ax.text(v + max(counts) * 0.02, i, f"{v:d}", va="center", fontsize=9, color=COLORS["secondary"])
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xlabel("Reviews Submitted")
    ax.set_title("Review Load per Contributor")
    ax.invert_yaxis()

    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 6. Bus-factor chart
# ---------------------------------------------------------------------------

def bus_factor_chart(
    cumulative_pcts: list[float],
    output_path: str,
) -> str:
    """Bar chart showing cumulative contribution percentage.

    A horizontal dashed line marks the 50 % threshold (the "bus factor"
    boundary).

    Parameters
    ----------
    cumulative_pcts:
        Cumulative contribution percentages, one entry per contributor
        (sorted descending by individual contribution).
    output_path:
        Destination PNG file path.

    Returns
    -------
    str
        The *output_path* that was written.
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(8, 4))

    x = np.arange(1, len(cumulative_pcts) + 1)
    bar_colors = [
        COLORS["primary"] if pct >= 50 else COLORS["secondary"]
        for pct in cumulative_pcts
    ]
    ax.bar(x, cumulative_pcts, color=bar_colors, edgecolor="white",
           linewidth=0.5, zorder=3)

    # 50 % threshold line
    ax.axhline(50, color=COLORS["danger"], linestyle="--", linewidth=1.5,
               label="50 % threshold", zorder=4)

    ax.set_xlabel("Number of Contributors")
    ax.set_ylabel("Cumulative % of Commits")
    ax.set_title("Bus Factor Analysis")
    ax.legend(frameon=False)

    # Integer tick marks on x-axis
    ax.set_xticks(x)

    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 7. Deploy (merge) day-of-week distribution
# ---------------------------------------------------------------------------

def deploy_day_distribution(day_counts: dict, output_path: str) -> str:
    """Vertical bar chart of merge counts by day of week.

    Weekend days (Saturday, Sunday) are highlighted in danger-red.

    Parameters
    ----------
    day_counts:
        Mapping of day name (e.g. ``"Mon"``, ``"Tue"``, ...) to merge count.
    output_path:
        Destination PNG file path.

    Returns
    -------
    str
        The *output_path* that was written.
    """
    _setup_style()

    day_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    counts = [day_counts.get(d, 0) for d in day_order]

    fig, ax = plt.subplots(figsize=(8, 4))

    bar_colors = [
        COLORS["danger"] if d in ("Sat", "Sun") else COLORS["primary"]
        for d in day_order
    ]

    ax.bar(day_order, counts, color=bar_colors, edgecolor="white",
           linewidth=0.5, zorder=3)
    for i, v in enumerate(counts):
        ax.text(i, v + max(counts) * 0.02, str(v), ha="center", fontsize=9, color=COLORS["secondary"])
    ax.set_ylabel("Merges")
    ax.set_title("Merge Activity by Day of Week")

    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 8. Repository bottleneck comparison
# ---------------------------------------------------------------------------

def repo_bottleneck_chart(
    repo_data: list[dict],
    output_path: str,
) -> str:
    """Grouped bar chart comparing median cycle time and PR volume per repo.

    Uses dual y-axes: left for cycle time (days), right for PR volume.

    Parameters
    ----------
    repo_data:
        List of dicts, each with keys ``repo``, ``median_cycle_time``, and
        ``pr_volume``.
    output_path:
        Destination PNG file path.

    Returns
    -------
    str
        The *output_path* that was written.
    """
    _setup_style()

    repos = [d["repo"] for d in repo_data]
    cycle_times = [d["median_cycle_time"] for d in repo_data]
    volumes = [d["pr_volume"] for d in repo_data]

    x = np.arange(len(repos))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(9, 5))

    # Cycle-time bars (left y-axis)
    ax1.bar(x - width / 2, cycle_times, width, color=COLORS["primary"],
            edgecolor="white", linewidth=0.5, alpha=0.85,
            label="Median Cycle Time (days)", zorder=3)
    ax1.set_ylabel("Cycle Time (days)")
    ax1.set_xlabel("")

    # PR-volume bars (right y-axis)
    ax2 = ax1.twinx()
    ax2.bar(x + width / 2, volumes, width, color=COLORS["secondary"],
            edgecolor="white", linewidth=0.5, alpha=0.85,
            label="PR Volume", zorder=3)
    ax2.set_ylabel("PR Volume")

    # Shared x-axis
    ax1.set_xticks(x)
    rotation = 45 if len(repos) > 4 else 0
    ha = "right" if rotation else "center"
    ax1.set_xticklabels(repos, rotation=rotation, ha=ha)

    ax1.set_title("Repository Bottleneck Comparison")

    # Combined legend
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, frameon=False,
               loc="upper left")

    # Restore right spine for the secondary y-axis
    ax2.spines["right"].set_visible(True)

    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    fig.savefig(output_path, dpi=_DPI)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 9. Orchestrator
# ---------------------------------------------------------------------------

def render_all_charts(all_metrics: dict, output_dir: str) -> dict[str, str]:
    """Render every chart that the available metrics support.

    Parameters
    ----------
    all_metrics:
        The dictionary returned by ``metrics.compute_all()``.  Keys used:

        * ``weekly_merge_counts`` -- list[int] (12 entries)
        * ``cycle_time_distribution`` -- list[float]
        * ``pr_cycle_time_days`` -- float
        * ``review_wait_by_repo`` -- dict[str, float]
        * ``contributor_commits`` -- list[tuple[str, int]]
        * ``review_load`` -- list[tuple[str, int]]
        * ``cumulative_pct`` -- list[float]
        * ``merges_by_day`` -- dict[int, int]
        * ``repo_bottleneck_chart_data`` -- list[dict]

    output_dir:
        Directory where PNG files will be written (must already exist).

    Returns
    -------
    dict[str, str]
        Mapping of chart name to absolute file path for each chart that was
        successfully rendered.
    """
    _setup_style()

    charts: dict[str, str] = {}

    def _path(name: str) -> str:
        return os.path.join(output_dir, f"{name}.png")

    # 1. Weekly merge trend
    try:
        data = all_metrics.get("weekly_merge_counts")
        if data and len(data) >= 12:
            charts["weekly_merge_trend"] = weekly_merge_trend(
                data, _path("weekly_merge_trend"),
            )
    except Exception:
        logger.warning("Failed to render weekly_merge_trend chart", exc_info=True)

    # 2. PR cycle-time distribution
    try:
        times = all_metrics.get("cycle_time_distribution")
        median = all_metrics.get("pr_cycle_time_days")
        if times and median is not None:
            charts["pr_cycle_time_distribution"] = pr_cycle_time_distribution(
                times, median, _path("pr_cycle_time_distribution"),
            )
    except Exception:
        logger.warning("Failed to render pr_cycle_time_distribution chart", exc_info=True)

    # 3. Review wait by repo
    try:
        waits = all_metrics.get("review_wait_by_repo")
        if waits:
            charts["review_wait_by_repo"] = review_wait_by_repo(
                waits, _path("review_wait_by_repo"),
            )
    except Exception:
        logger.warning("Failed to render review_wait_by_repo chart", exc_info=True)

    # 4. Commits per contributor
    try:
        contribs = all_metrics.get("contributor_commits")
        if contribs:
            charts["commits_per_contributor"] = commits_per_contributor(
                contribs, _path("commits_per_contributor"),
            )
    except Exception:
        logger.warning("Failed to render commits_per_contributor chart", exc_info=True)

    # 5. Review load
    try:
        reviewers = all_metrics.get("review_load")
        if reviewers:
            charts["review_load"] = review_load_chart(
                reviewers, _path("review_load"),
            )
    except Exception:
        logger.warning("Failed to render review_load chart", exc_info=True)

    # 6. Bus factor
    try:
        cum_pcts = all_metrics.get("cumulative_pct")
        if cum_pcts:
            charts["bus_factor"] = bus_factor_chart(
                cum_pcts, _path("bus_factor"),
            )
    except Exception:
        logger.warning("Failed to render bus_factor chart", exc_info=True)

    # 7. Deploy day distribution
    try:
        day_counts = all_metrics.get("merges_by_day")
        if day_counts:
            # Convert integer day keys (0=Mon..6=Sun) to day name strings
            day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            day_counts_named = {day_names[k]: v for k, v in day_counts.items() if isinstance(k, int)}
            if not day_counts_named:
                day_counts_named = day_counts  # already string-keyed
            charts["deploy_day_distribution"] = deploy_day_distribution(
                day_counts_named, _path("deploy_day_distribution"),
            )
    except Exception:
        logger.warning("Failed to render deploy_day_distribution chart", exc_info=True)

    # 8. Repo bottleneck
    try:
        bottlenecks = all_metrics.get("repo_bottleneck_chart_data")
        if bottlenecks:
            charts["repo_bottleneck"] = repo_bottleneck_chart(
                bottlenecks, _path("repo_bottleneck"),
            )
    except Exception:
        logger.warning("Failed to render repo_bottleneck chart", exc_info=True)

    return charts
