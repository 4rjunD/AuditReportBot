"""NexFlow Audit -- two-pass insight generation.

Pass 1: Rule-based findings derived from computed metrics.
Pass 2: Claude API narrative that turns raw findings into a polished
        consultant-grade audit report.
"""

from __future__ import annotations

import json
import logging
import statistics
from typing import Any

import anthropic

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, CLAUDE_MAX_TOKENS, THRESHOLDS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pass 1 -- Rule-Based Findings
# ---------------------------------------------------------------------------


def generate_findings(
    all_metrics: dict,
    score_breakdown: dict,
    data: dict,
) -> list[dict]:
    """Produce a prioritised list of rule-based findings.

    Parameters
    ----------
    all_metrics:
        Output of ``metrics.compute_all()``.
    score_breakdown:
        Output of ``scoring.compute_health_score()``.
    data:
        The normalised merged dict produced by ``normalizer.normalize()``.

    Returns
    -------
    list[dict]
        Up to 15 findings sorted by severity (critical first).  Each dict
        has keys ``severity``, ``category``, ``title``, ``detail``, and
        ``metric_value``.
    """

    findings: list[dict] = []

    # -- helpers ----------------------------------------------------------
    def _m(key: str, default: Any = None) -> Any:
        """Retrieve a metric value with a fallback."""
        return all_metrics.get(key, default)

    def _add(
        severity: str,
        category: str,
        title: str,
        detail: str,
        metric_value: float,
    ) -> None:
        findings.append(
            {
                "severity": severity,
                "category": category,
                "title": title,
                "detail": detail,
                "metric_value": metric_value,
            }
        )

    # 1. High Concentration Risk -----------------------------------------
    contributor_breakdown = data.get("contributor_breakdown", [])
    if len(contributor_breakdown) >= 2:
        total_commits = sum(c.get("total_commits", 0) for c in contributor_breakdown)
        if total_commits > 0:
            top2_commits = sum(
                c.get("total_commits", 0) for c in contributor_breakdown[:2]
            )
            pct = top2_commits / total_commits * 100
            if pct > 65:
                _add(
                    severity="critical",
                    category="contributor_distribution",
                    title="High Concentration Risk",
                    detail=(
                        f"If the top 2 contributors leave, shipping velocity "
                        f"drops by {pct:.0f}%."
                    ),
                    metric_value=round(pct, 1),
                )

    # 2. Code Review Bottleneck ------------------------------------------
    ttfr = _m("time_to_first_review_hours")
    if ttfr is not None and ttfr > 24:
        _add(
            severity="critical",
            category="pr_pipeline",
            title="Code Review Bottleneck",
            detail=(
                f"PRs wait {ttfr:.0f} hours before anyone looks at them."
            ),
            metric_value=round(ttfr, 1),
        )

    # 3. Team Decelerating -----------------------------------------------
    velocity_trend = _m("velocity_trend_pct")
    if velocity_trend is not None and velocity_trend < -10:
        severity = "critical" if velocity_trend < -25 else "warning"
        _add(
            severity=severity,
            category="shipping_velocity",
            title="Team Decelerating",
            detail=(
                f"{abs(velocity_trend):.0f}% fewer PRs merged this month "
                f"vs last month."
            ),
            metric_value=round(velocity_trend, 1),
        )

    # 4. Single Point of Failure -----------------------------------------
    bus_factor = _m("bus_factor")
    if bus_factor is not None and bus_factor == 1:
        _add(
            severity="critical",
            category="contributor_distribution",
            title="Single Point of Failure",
            detail=(
                "Critical repos depend entirely on one contributor."
            ),
            metric_value=1.0,
        )

    # 5. Stale PR Backlog ------------------------------------------------
    stale_prs = _m("stale_prs")
    if stale_prs is None:
        stale_prs = data.get("stale_prs")
    if stale_prs is not None:
        stale_prs = int(stale_prs)
        if stale_prs > 10:
            _add(
                severity="critical",
                category="pr_pipeline",
                title="Stale PR Backlog",
                detail=(
                    f"{stale_prs} PRs open 7+ days with no activity. "
                    f"Finished work sitting on the shelf."
                ),
                metric_value=float(stale_prs),
            )

    # 6. Burnout Signal --------------------------------------------------
    weekend_pct = _m("weekend_work_pct")
    if weekend_pct is not None and weekend_pct > 15:
        _add(
            severity="warning",
            category="workload_balance",
            title="Burnout Signal",
            detail=(
                f"{weekend_pct:.1f}% of commits happen on weekends."
            ),
            metric_value=round(weekend_pct, 1),
        )

    # 7. Severe Workload Imbalance ---------------------------------------
    workload_gini = _m("workload_gini")
    if workload_gini is not None and workload_gini > 0.6:
        # Compute top-to-median ratio for the detail string.
        commit_counts = [
            c.get("total_commits", 0) for c in contributor_breakdown
        ]
        if commit_counts:
            median_val = statistics.median(commit_counts) or 1
            top_val = max(commit_counts)
            ratio = top_val / median_val
        else:
            ratio = 0.0

        _add(
            severity="critical",
            category="workload_balance",
            title="Severe Workload Imbalance",
            detail=(
                f"Top contributor doing {ratio:.1f}x the work of the "
                f"median engineer."
            ),
            metric_value=round(workload_gini, 2),
        )

    # 8. Oversized PRs ---------------------------------------------------
    avg_pr_size = _m("avg_pr_size_lines")
    if avg_pr_size is not None and avg_pr_size > 500:
        _add(
            severity="warning",
            category="code_health",
            title="Oversized PRs",
            detail=(
                f"Average PR is {avg_pr_size:.0f} lines. PRs that large "
                f"don't get real reviews."
            ),
            metric_value=round(avg_pr_size, 0),
        )

    # 9. Single-Owner Repository -----------------------------------------
    repo_stats = data.get("repo_stats", [])
    for repo in repo_stats:
        top_pct = repo.get("top_contributor_pct")
        if top_pct is not None and top_pct >= 80:
            repo_name = repo.get("name", "unknown")
            _add(
                severity="warning",
                category="contributor_distribution",
                title="Single-Owner Repository",
                detail=(
                    f"{repo_name} has one person writing "
                    f"{top_pct:.0f}% of the code."
                ),
                metric_value=round(top_pct, 1),
            )

    # 10. Review Bottleneck (concentration) ------------------------------
    review_concentration = _m("review_concentration_pct")
    if review_concentration is not None and review_concentration > 40:
        _add(
            severity="warning",
            category="bottleneck_detection",
            title="Review Bottleneck",
            detail=(
                f"One person handles {review_concentration:.0f}% of all "
                f"code reviews."
            ),
            metric_value=round(review_concentration, 1),
        )

    # -- Sort and trim ---------------------------------------------------
    severity_order = {"critical": 0, "warning": 1}
    findings.sort(key=lambda f: severity_order.get(f["severity"], 99))
    return findings[:15]


# ---------------------------------------------------------------------------
# Pass 2 -- Claude API Narrative
# ---------------------------------------------------------------------------

_PROMPT_TEMPLATE = """\
You are a $500/hr senior engineering consultant writing a 90-day engineering \
audit for {company_name}'s VP of Engineering. The org has {total_contributors} \
contributors, {total_commits_90d} commits in 90 days, across {repos_active} \
active repos.

Here are the raw findings from analyzing their public GitHub activity:

{findings_json}

Do NOT use markdown headers (#) or trailing # characters. Use plain paragraph \
text. Bold text with **double asterisks** only.

Write like a senior engineering consultant analyzing for a VP of Engineering. \
Reference specific repos, contributors, and metrics by name. Frame every \
problem in terms of engineering velocity impact: lost eng-hours, delayed \
deploys, risk exposure. Every sentence must be backed by a number from the \
data above. No filler, no hedging, no generic advice.

Write the following sections for the PDF report:

1. EXECUTIVE SUMMARY: 3-4 sentences for a technical executive. Mention the \
health score ({score}/10). Quantify the biggest risk in eng-hours or \
deployment frequency. Be direct and specific.

2. TOP 3 PROBLEMS: Pick the three most critical findings. For each:
   - Bold headline (under 10 words)
   - One sentence explaining what it's costing them, with a **quantified \
business cost estimate** (e.g., "~40 eng-hours/week lost to review queuing", \
"2-3 day deploy delay per cycle", "$X00K/yr in idle engineer time")
   - The specific metric backing it up
   - A "What NexFlow detects" note (one sentence) explaining how continuous \
monitoring catches this problem before it compounds

3. INTERPRETATION PARAGRAPHS: For each of the 5 chart sections (PR Pipeline, \
Shipping Velocity, Team Distribution, Bottleneck Map, Workload Balance), \
write a 2-3 sentence interpretation. Connect the data to real business \
consequences: eng-hours lost, deploy velocity impact, attrition risk. \
Reference specific repo names and contributor counts where available. For \
each section, include a brief "What NexFlow detects" note showing how \
continuous monitoring surfaces this.

4. RECOMMENDATIONS: 3-5 specific, actionable recommendations tied directly \
to findings. Each must include:
   - The specific change to make (not generic advice)
   - The expected quantified impact (e.g., "reduce median cycle time from \
5.2d to <2d", "recover ~20 eng-hours/week")
   - Which repos or teams to target first

Tone: Direct, data-driven, zero filler. You are a $500/hr consultant \
presenting to a VP of Engineering who has 15 minutes. Every sentence must \
reference a specific number, repo, or contributor from the data. If something \
is bad, say it plainly and quantify the cost.\
"""


def _build_prompt(
    company_name: str,
    data: dict,
    all_metrics: dict,
    health_score: float,
    findings: list[dict],
) -> str:
    """Render the Claude prompt with concrete numbers."""
    return _PROMPT_TEMPLATE.format(
        company_name=company_name,
        total_contributors=data.get("total_contributors", "N/A"),
        total_commits_90d=data.get("total_commits_90d", "N/A"),
        repos_active=data.get("repos_active", "N/A"),
        findings_json=json.dumps(findings, indent=2),
        score=f"{health_score:.1f}",
    )


def _parse_sections(text: str) -> dict:
    """Parse the Claude response into structured sections.

    The response is expected to contain headers such as
    ``EXECUTIVE SUMMARY``, ``TOP 3 PROBLEMS``, ``INTERPRETATION PARAGRAPHS``,
    and ``RECOMMENDATIONS``.  We do best-effort splitting -- if a header is
    missing the corresponding value will be empty / an empty list.
    """

    # Normalise common header variations.
    section_markers = [
        ("EXECUTIVE SUMMARY", "executive_summary"),
        ("TOP 3 PROBLEMS", "top_3_problems"),
        ("INTERPRETATION PARAGRAPHS", "interpretations"),
        ("RECOMMENDATIONS", "recommendations"),
    ]

    # Find offsets for each section header.
    positions: list[tuple[int, str, str]] = []
    text_upper = text.upper()
    for marker, key in section_markers:
        idx = text_upper.find(marker)
        if idx != -1:
            positions.append((idx, marker, key))

    positions.sort(key=lambda p: p[0])

    raw_sections: dict[str, str] = {}
    for i, (pos, marker, key) in enumerate(positions):
        start = pos + len(marker)
        # Skip past any colon / newline right after the header.
        while start < len(text) and text[start] in (":", "\n", " ", "#"):
            start += 1
        end = positions[i + 1][0] if i + 1 < len(positions) else len(text)
        raw_sections[key] = text[start:end].strip()

    # -- executive_summary ------------------------------------------------
    executive_summary = raw_sections.get("executive_summary", "")

    # -- top_3_problems ---------------------------------------------------
    top_3_raw = raw_sections.get("top_3_problems", "")
    top_3_problems = _parse_top_3(top_3_raw)

    # -- interpretations --------------------------------------------------
    interp_raw = raw_sections.get("interpretations", "")
    interpretations = _parse_interpretations(interp_raw)

    # -- recommendations --------------------------------------------------
    rec_raw = raw_sections.get("recommendations", "")
    recommendations = _parse_recommendations(rec_raw)

    return {
        "executive_summary": executive_summary,
        "top_3_problems": top_3_problems,
        "interpretations": interpretations,
        "recommendations": recommendations,
    }


def _parse_top_3(raw: str) -> list[dict]:
    """Extract up to 3 problem dicts from the TOP 3 PROBLEMS section."""
    problems: list[dict] = []
    # Split on numbered items (1., 2., 3.) or bold markdown (**...**).
    lines = raw.split("\n")
    current: dict[str, str] = {}
    buffer: list[str] = []

    def _flush() -> None:
        if buffer:
            text = " ".join(buffer).strip()
            if not current:
                current["title"] = text
            else:
                # Try to separate cost sentence and metric.
                parts = text.split(". ")
                current.setdefault("cost", parts[0] if parts else text)
                current.setdefault(
                    "metric", parts[1] if len(parts) > 1 else ""
                )
            buffer.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Detect a new numbered item.
        if (
            len(stripped) > 2
            and stripped[0].isdigit()
            and stripped[1] in (".", ")")
        ):
            _flush()
            if current and "title" in current:
                problems.append(current)
            current = {}
            buffer.append(stripped[2:].strip().strip("*").strip())
        elif stripped.startswith("**"):
            _flush()
            if current and "title" in current:
                problems.append(current)
            current = {}
            buffer.append(stripped.strip("*").strip())
        elif stripped.startswith("- ") or stripped.startswith("* "):
            _flush()
            buffer.append(stripped[2:].strip())
        else:
            buffer.append(stripped)

    _flush()
    if current and "title" in current:
        problems.append(current)

    # Ensure consistent keys.
    for p in problems:
        p.setdefault("title", "")
        p.setdefault("cost", "")
        p.setdefault("metric", "")

    return problems[:3]


def _parse_interpretations(raw: str) -> dict:
    """Map chart section names to their interpretation paragraphs."""
    section_keys = [
        ("PR PIPELINE", "pr_pipeline"),
        ("SHIPPING VELOCITY", "shipping_velocity"),
        ("TEAM DISTRIBUTION", "team_distribution"),
        ("BOTTLENECK MAP", "bottleneck_map"),
        ("WORKLOAD BALANCE", "workload_balance"),
    ]

    result: dict[str, str] = {
        "pr_pipeline": "",
        "shipping_velocity": "",
        "team_distribution": "",
        "bottleneck_map": "",
        "workload_balance": "",
    }

    raw_upper = raw.upper()
    positions: list[tuple[int, str, str]] = []
    for marker, key in section_keys:
        idx = raw_upper.find(marker)
        if idx != -1:
            positions.append((idx, marker, key))

    positions.sort(key=lambda p: p[0])

    for i, (pos, marker, key) in enumerate(positions):
        start = pos + len(marker)
        while start < len(raw) and raw[start] in (":", "\n", " ", "#", "*"):
            start += 1
        end = positions[i + 1][0] if i + 1 < len(positions) else len(raw)
        result[key] = raw[start:end].strip()

    return result


def _parse_recommendations(raw: str) -> list[str]:
    """Extract a list of recommendation strings."""
    recs: list[str] = []
    lines = raw.split("\n")
    buffer: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if buffer:
                recs.append(" ".join(buffer).strip())
                buffer = []
            continue
        # Numbered or bulleted item starts a new recommendation.
        if (
            (len(stripped) > 2 and stripped[0].isdigit() and stripped[1] in (".", ")"))
            or stripped.startswith("- ")
            or stripped.startswith("* ")
        ):
            if buffer:
                recs.append(" ".join(buffer).strip())
                buffer = []
            # Strip the leading marker.
            if stripped[0].isdigit():
                stripped = stripped[2:].strip()
            else:
                stripped = stripped[2:].strip()
        buffer.append(stripped)

    if buffer:
        recs.append(" ".join(buffer).strip())

    return [r for r in recs if r][:5]


async def generate_narrative(
    company_name: str,
    data: dict,
    all_metrics: dict,
    health_score: float,
    findings: list[dict],
) -> dict:
    """Call the Claude API to produce the narrative sections for the report.

    Parameters
    ----------
    company_name:
        Human-readable company / org name.
    data:
        Normalised data dict (output of ``normalizer.normalize``).
    all_metrics:
        Output of ``metrics.compute_all()``.
    health_score:
        Overall health score (0--10).
    findings:
        Output of :func:`generate_findings`.

    Returns
    -------
    dict
        Keys: ``executive_summary`` (str), ``top_3_problems`` (list[dict]),
        ``interpretations`` (dict), ``recommendations`` (list[str]).
    """

    prompt = _build_prompt(company_name, data, all_metrics, health_score, findings)

    try:
        client = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
        message = await client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=CLAUDE_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )

        response_text = message.content[0].text
        logger.info(
            "Claude narrative generated for %s (%d chars)",
            company_name,
            len(response_text),
        )

        return _parse_sections(response_text)

    except Exception:
        logger.exception(
            "Claude API call failed for %s -- falling back to template narrative",
            company_name,
        )
        return generate_narrative_fallback(
            company_name, data, all_metrics, health_score, findings
        )


# ---------------------------------------------------------------------------
# Fallback narrative (no API required)
# ---------------------------------------------------------------------------


def generate_narrative_fallback(
    company_name: str,
    data: dict,
    all_metrics: dict,
    health_score: float,
    findings: list[dict],
) -> dict:
    """Produce a basic template-based narrative when the Claude API is unavailable.

    Returns the same structure as :func:`generate_narrative` so callers
    can use either interchangeably.
    """

    total_contributors = data.get("total_contributors", "N/A")
    total_commits = data.get("total_commits_90d", "N/A")
    repos_active = data.get("repos_active", "N/A")

    # -- Executive summary ------------------------------------------------
    critical_count = sum(1 for f in findings if f["severity"] == "critical")
    warning_count = sum(1 for f in findings if f["severity"] == "warning")

    if health_score >= 7:
        health_word = "healthy"
    elif health_score >= 4:
        health_word = "moderate"
    else:
        health_word = "concerning"

    executive_summary = (
        f"{company_name}'s engineering health score is {health_score:.1f}/10, "
        f"which is {health_word}. "
        f"Across {repos_active} active repositories, {total_contributors} "
        f"contributors shipped {total_commits} commits in the last 90 days. "
        f"The audit identified {critical_count} critical and {warning_count} "
        f"warning-level findings that require attention."
    )

    # -- Top 3 problems ---------------------------------------------------
    critical_findings = [f for f in findings if f["severity"] == "critical"]
    top_findings = (critical_findings + findings)[:3]

    top_3_problems: list[dict] = []
    for f in top_findings:
        top_3_problems.append(
            {
                "title": f["title"],
                "cost": f["detail"],
                "metric": f"Metric value: {f['metric_value']}",
            }
        )

    # -- Interpretations --------------------------------------------------
    # Build interpretations from all_metrics and findings since we do not
    # have access to score_breakdown in the fallback path.
    interpretations: dict[str, str] = {}

    # Group findings by category for quick lookup.
    findings_by_cat: dict[str, list[dict]] = {}
    for f in findings:
        findings_by_cat.setdefault(f["category"], []).append(f)

    # PR Pipeline
    ttfr_val = all_metrics.get("time_to_first_review_hours")
    merge_rate = all_metrics.get("pr_merge_rate_pct")
    pr_issues = findings_by_cat.get("pr_pipeline", [])
    if pr_issues:
        interpretations["pr_pipeline"] = (
            f"The PR pipeline shows strain. "
            f"Time to first review is {ttfr_val:.0f} hours and "
            f"merge rate sits at {merge_rate:.0f}%. "
            f"{'Review turnaround needs immediate attention.' if ttfr_val and ttfr_val > 24 else 'Review latency is within acceptable bounds.'}"
        )
    else:
        interpretations["pr_pipeline"] = (
            f"The PR pipeline is operating normally with a "
            f"merge rate of {merge_rate if merge_rate is not None else 'N/A'}%."
        )

    # Shipping Velocity
    vel_trend = all_metrics.get("velocity_trend_pct")
    vel_issues = findings_by_cat.get("shipping_velocity", [])
    if vel_issues:
        interpretations["shipping_velocity"] = (
            f"Shipping velocity is declining at {abs(vel_trend):.0f}% month-over-month. "
            f"This trajectory, if sustained, will compound and erode delivery capacity."
        )
    else:
        interpretations["shipping_velocity"] = (
            f"Shipping velocity is stable. "
            f"The team is maintaining a consistent merge cadence."
        )

    # Team Distribution
    bus_factor = all_metrics.get("bus_factor")
    dist_issues = findings_by_cat.get("contributor_distribution", [])
    if dist_issues:
        interpretations["team_distribution"] = (
            f"Contribution distribution is uneven with a bus factor of "
            f"{bus_factor if bus_factor is not None else 'N/A'}. "
            f"Knowledge is concentrated in too few people, creating organisational risk."
        )
    else:
        interpretations["team_distribution"] = (
            f"Contributions are reasonably spread across the team. "
            f"Bus factor is {bus_factor if bus_factor is not None else 'N/A'}."
        )

    # Bottleneck Map
    review_conc = all_metrics.get("review_concentration_pct")
    bn_issues = findings_by_cat.get("bottleneck_detection", [])
    if bn_issues:
        interpretations["bottleneck_map"] = (
            f"A review bottleneck exists: one person handles "
            f"{review_conc:.0f}% of all reviews. "
            f"This creates a single point of failure in the quality gate."
        )
    else:
        interpretations["bottleneck_map"] = (
            "No severe review bottlenecks detected. "
            "Review load appears distributed across the team."
        )

    # Workload Balance
    gini = all_metrics.get("workload_gini")
    weekend = all_metrics.get("weekend_work_pct")
    wl_issues = findings_by_cat.get("workload_balance", [])
    if wl_issues:
        interpretations["workload_balance"] = (
            f"Workload is unevenly distributed (Gini {gini:.2f}). "
            f"Weekend commit rate is {weekend:.1f}%, signaling potential burnout risk."
        )
    else:
        interpretations["workload_balance"] = (
            "Workload balance is within acceptable bounds. "
            "No burnout indicators detected."
        )

    # -- Recommendations --------------------------------------------------
    recommendations: list[str] = []
    seen_categories: set[str] = set()
    for f in findings[:5]:
        cat = f["category"]
        if cat in seen_categories:
            continue
        seen_categories.add(cat)
        recommendations.append(
            f"Address \"{f['title']}\": {f['detail']} "
            f"Prioritise fixes in the {cat.replace('_', ' ')} area."
        )

    if not recommendations:
        recommendations.append(
            "Continue monitoring key metrics and maintain current practices."
        )

    return {
        "executive_summary": executive_summary,
        "top_3_problems": top_3_problems,
        "interpretations": interpretations,
        "recommendations": recommendations[:5],
    }
