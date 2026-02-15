"""Composite health-score computation (1-10) from collected metrics.

Each raw metric is classified as healthy / warning / critical, mapped to a
1-10 numeric score via linear interpolation, grouped into weighted categories,
and finally rolled up into a single composite score.
"""

from __future__ import annotations

from config import THRESHOLDS, SCORING_WEIGHTS

# ---------------------------------------------------------------------------
# Metric classification helpers
# ---------------------------------------------------------------------------

# Metrics where a *lower* value is better (value <= healthy -> "healthy").
_LOWER_IS_BETTER: set[str] = {
    "time_to_first_review_hours",
    "pr_cycle_time_days",
    "stale_prs",
    "review_cycles_avg",
    "top1_concentration_pct",
    "top3_concentration_pct",
    "workload_gini",
    "avg_pr_size_lines",
    "weekend_work_pct",
    "code_churn_rate",
}

# Metrics where a *higher* value is better (value >= healthy -> "healthy").
_HIGHER_IS_BETTER: set[str] = {
    "pr_merge_rate_pct",
    "bus_factor",
}

# Category -> list of (metric_key_in_data, threshold_key) pairs.
# When the metric key in the incoming data differs from the THRESHOLDS key we
# map explicitly; otherwise both names are the same.
_CATEGORY_METRICS: dict[str, list[tuple[str, str | None]]] = {
    "pr_pipeline": [
        ("time_to_first_review_hours", None),
        ("pr_cycle_time_days", None),
        ("stale_prs", None),
        ("pr_merge_rate_pct", None),
        ("review_cycles_avg", None),
    ],
    "shipping_velocity": [
        ("velocity_trend_pct", None),
        ("merges_per_engineer_per_week", None),  # special range logic
        ("week_over_week_variance", None),
    ],
    "contributor_distribution": [
        ("top1_pct", "top1_concentration_pct"),
        ("bus_factor", None),
        ("workload_gini", None),
    ],
    "bottleneck_detection": [
        ("active_dormant_ratio", None),
        ("single_owner_repos", None),
        ("large_pr_ratio", None),
    ],
    "workload_balance": [
        ("weekend_work_pct", None),
        ("after_hours_ratio", None),
        ("review_concentration", None),
    ],
    "code_health": [
        ("code_churn_rate", None),
        ("avg_pr_size_lines", None),
    ],
}


# ---------------------------------------------------------------------------
# 1. classify_metric
# ---------------------------------------------------------------------------

def classify_metric(value, metric_name: str) -> str:
    """Return ``"healthy"``, ``"warning"``, or ``"critical"`` for *value*.

    The comparison direction depends on the metric semantics:

    * **Lower-is-better** – ``value <= healthy`` is healthy, ``<= warning``
      is warning, else critical.
    * **Higher-is-better** – ``value >= healthy`` is healthy, ``>= warning``
      is warning, else critical.
    * **velocity_trend_pct** – treated like higher-is-better (less negative
      is healthier).
    * **merges_per_engineer_per_week** – range metric: the value should sit
      between the *low* healthy and *high* healthy bounds.  Outside the
      warning bounds is critical.

    If *metric_name* is not present in ``THRESHOLDS`` the function falls back
    to a simple lower-is-better heuristic with no thresholds and returns
    ``"warning"`` as a safe default.
    """

    # --- Special case: merges per engineer per week (range metric) ----------
    if metric_name == "merges_per_engineer_per_week":
        low = THRESHOLDS["merges_per_eng_per_week_low"]
        high = THRESHOLDS["merges_per_eng_per_week_high"]

        # Healthy: within [low_healthy, high_healthy]
        if low["healthy"] <= value <= high["healthy"]:
            return "healthy"

        # Warning: within [low_warning, high_warning] but outside healthy
        if low["warning"] <= value <= high["warning"]:
            return "warning"

        return "critical"

    # --- Velocity trend (higher / less-negative is better) ------------------
    if metric_name == "velocity_trend_pct":
        thresh = THRESHOLDS.get(metric_name)
        if thresh is None:
            return "warning"
        if value >= thresh["healthy"]:
            return "healthy"
        if value >= thresh["warning"]:
            return "warning"
        return "critical"

    # --- Generic threshold lookup -------------------------------------------
    thresh = THRESHOLDS.get(metric_name)
    if thresh is None:
        return "warning"  # safe fallback for unknown metrics

    if metric_name in _LOWER_IS_BETTER:
        if value <= thresh["healthy"]:
            return "healthy"
        if value <= thresh["warning"]:
            return "warning"
        return "critical"

    if metric_name in _HIGHER_IS_BETTER:
        if value >= thresh["healthy"]:
            return "healthy"
        if value >= thresh["warning"]:
            return "warning"
        return "critical"

    # Fallback: treat as lower-is-better
    if value <= thresh["healthy"]:
        return "healthy"
    if value <= thresh["warning"]:
        return "warning"
    return "critical"


# ---------------------------------------------------------------------------
# 2. score_metric
# ---------------------------------------------------------------------------

def _lerp(value: float, lo: float, hi: float, score_lo: float, score_hi: float) -> float:
    """Linearly interpolate *value* between *lo*/*hi* into [score_lo, score_hi].

    The result is clamped to [score_lo, score_hi].
    """
    if hi == lo:
        return (score_lo + score_hi) / 2.0
    t = (value - lo) / (hi - lo)
    t = max(0.0, min(1.0, t))
    return score_lo + t * (score_hi - score_lo)


def score_metric(value, metric_name: str) -> float:
    """Return a numeric score in [1, 10] for *value*.

    * healthy range  -> score in [7, 10]
    * warning range  -> score in [4, 7)
    * critical range -> score in [1, 4)

    Within each band the score is linearly interpolated so that values
    closer to the "good" end of the band receive a higher score.
    """

    # --- merges_per_engineer_per_week (range metric) ------------------------
    if metric_name == "merges_per_engineer_per_week":
        low = THRESHOLDS["merges_per_eng_per_week_low"]
        high = THRESHOLDS["merges_per_eng_per_week_high"]

        low_healthy = low["healthy"]    # 1.5
        high_healthy = high["healthy"]  # 3.0
        low_warning = low["warning"]    # 0.5
        high_warning = high["warning"]  # 5.0

        # Midpoint of healthy range is "perfect"
        mid = (low_healthy + high_healthy) / 2.0

        status = classify_metric(value, metric_name)

        if status == "healthy":
            # Distance from midpoint, normalised to half-width
            half = (high_healthy - low_healthy) / 2.0
            dist = abs(value - mid)
            return _lerp(dist, 0, half, 10.0, 7.0)

        if status == "warning":
            if value < low_healthy:
                return _lerp(value, low_warning, low_healthy, 4.0, 7.0)
            else:
                return _lerp(value, high_healthy, high_warning, 7.0, 4.0)

        # critical
        if value < low_warning:
            return _lerp(value, 0, low_warning, 1.0, 4.0)
        else:
            # above high_warning
            return _lerp(value, high_warning, high_warning * 2, 4.0, 1.0)

    # --- velocity_trend_pct -------------------------------------------------
    if metric_name == "velocity_trend_pct":
        thresh = THRESHOLDS.get(metric_name)
        if thresh is None:
            return 5.0

        healthy_val = thresh["healthy"]   # -10
        warning_val = thresh["warning"]   # -25

        status = classify_metric(value, metric_name)

        if status == "healthy":
            # value >= healthy_val; map [healthy_val, healthy_val + range] -> [7, 10]
            upper_bound = healthy_val + abs(healthy_val - warning_val)
            return _lerp(value, healthy_val, upper_bound, 7.0, 10.0)

        if status == "warning":
            return _lerp(value, warning_val, healthy_val, 4.0, 7.0)

        # critical: value < warning_val
        extreme = warning_val - abs(healthy_val - warning_val)
        return _lerp(value, extreme, warning_val, 1.0, 4.0)

    # --- Generic metrics ----------------------------------------------------
    thresh = THRESHOLDS.get(metric_name)
    if thresh is None:
        return 5.0  # no threshold info => neutral

    healthy_val = thresh["healthy"]
    warning_val = thresh["warning"]

    status = classify_metric(value, metric_name)

    if metric_name in _LOWER_IS_BETTER:
        # Lower is better: 0 -> 10 ... healthy -> 7 ... warning -> 4 ... beyond -> 1
        if status == "healthy":
            return _lerp(value, 0, healthy_val, 10.0, 7.0)
        if status == "warning":
            return _lerp(value, healthy_val, warning_val, 7.0, 4.0)
        # critical
        beyond = warning_val + (warning_val - healthy_val)
        if beyond <= warning_val:
            beyond = warning_val * 2 if warning_val > 0 else 1
        return _lerp(value, warning_val, beyond, 4.0, 1.0)

    if metric_name in _HIGHER_IS_BETTER:
        # Higher is better: above healthy -> 10 ... healthy -> 7 ... warning -> 4 ... 0 -> 1
        if status == "healthy":
            upper = healthy_val + (healthy_val - warning_val)
            return _lerp(value, healthy_val, upper, 7.0, 10.0)
        if status == "warning":
            return _lerp(value, warning_val, healthy_val, 4.0, 7.0)
        # critical
        return _lerp(value, 0, warning_val, 1.0, 4.0)

    # Absolute fallback (treat as lower-is-better)
    if status == "healthy":
        return _lerp(value, 0, healthy_val, 10.0, 7.0)
    if status == "warning":
        return _lerp(value, healthy_val, warning_val, 7.0, 4.0)
    beyond = warning_val + (warning_val - healthy_val)
    if beyond <= warning_val:
        beyond = warning_val * 2 if warning_val > 0 else 1
    return _lerp(value, warning_val, beyond, 4.0, 1.0)


# ---------------------------------------------------------------------------
# 3. score_category
# ---------------------------------------------------------------------------

def score_category(category_name: str, metrics: dict) -> tuple[float, dict]:
    """Score all metrics that belong to *category_name*.

    Parameters
    ----------
    category_name:
        One of the keys in :data:`SCORING_WEIGHTS`.
    metrics:
        Flat dict of metric-name -> numeric value (as returned by
        ``metrics.compute_all()`` or a sub-section of it).

    Returns
    -------
    (category_score, details)
        *category_score* is the average of the individual metric scores
        (only metrics present in *metrics* are considered).
        *details* maps each scored metric to ``{value, score, status}``.
    """

    metric_specs = _CATEGORY_METRICS.get(category_name, [])
    details: dict[str, dict] = {}
    scores: list[float] = []

    for data_key, threshold_key in metric_specs:
        if data_key not in metrics:
            continue

        value = metrics[data_key]
        # Use the explicit threshold key if provided, otherwise the data key.
        t_key = threshold_key if threshold_key else data_key

        status = classify_metric(value, t_key)
        sc = score_metric(value, t_key)

        details[data_key] = {
            "value": value,
            "score": round(sc, 2),
            "status": status,
        }
        scores.append(sc)

    category_score = round(sum(scores) / len(scores), 2) if scores else 5.0
    return category_score, details


# ---------------------------------------------------------------------------
# 4. compute_health_score
# ---------------------------------------------------------------------------

def compute_health_score(all_metrics: dict) -> tuple[float, dict]:
    """Compute the weighted composite health score (1-10).

    Parameters
    ----------
    all_metrics:
        The full metrics dictionary produced by ``metrics.compute_all()``.
        It should be a flat dict (or at least contain the metric keys at
        the top level).

    Returns
    -------
    (composite_score, category_breakdown)
        *composite_score* is the weighted average of all category scores,
        clamped to [1, 10].
        *category_breakdown* maps each category name to::

            {
                "score": float,
                "weight": float,
                "metrics_detail": { metric_key: {value, score, status}, ... }
            }
    """

    category_breakdown: dict[str, dict] = {}
    weighted_sum = 0.0
    total_weight = 0.0

    for category, weight in SCORING_WEIGHTS.items():
        cat_metrics = all_metrics.get(category, {})
        cat_score, cat_details = score_category(category, cat_metrics)
        category_breakdown[category] = {
            "score": cat_score,
            "weight": weight,
            "metrics_detail": cat_details,
        }
        weighted_sum += cat_score * weight
        total_weight += weight

    composite = weighted_sum / total_weight if total_weight > 0 else 5.0
    composite = round(max(1.0, min(10.0, composite)), 2)

    return composite, category_breakdown
