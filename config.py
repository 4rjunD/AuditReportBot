"""NexFlow Audit — configuration, thresholds, branding, API settings."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------
GITHUB_TOKENS: list[str] = [
    t.strip() for t in os.getenv("GITHUB_TOKENS", "").split(",") if t.strip()
]
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
CACHE_DIR = Path(os.getenv("NEXFLOW_CACHE_DIR", Path.home() / ".nexflow" / "cache"))
OUTPUT_DIR = Path(os.getenv("NEXFLOW_OUTPUT_DIR", Path.cwd() / "reports"))

# ---------------------------------------------------------------------------
# GitHub API
# ---------------------------------------------------------------------------
GITHUB_API_BASE = "https://api.github.com"
GITHUB_MAX_CONCURRENT = 10
GITHUB_MAX_RETRIES = 5
GITHUB_BACKOFF_BASE = 1  # seconds — exponential: 1, 2, 4, 8, 16
CACHE_TTL_SECONDS = 6 * 3600  # 6 hours

# ---------------------------------------------------------------------------
# Claude API
# ---------------------------------------------------------------------------
CLAUDE_MODEL = "claude-sonnet-4-5-20250929"
CLAUDE_MAX_TOKENS = 4096

# ---------------------------------------------------------------------------
# Analysis window
# ---------------------------------------------------------------------------
ANALYSIS_DAYS = 90

# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------
DEFAULT_WORKERS = 5

# ---------------------------------------------------------------------------
# Chart palette (NexFlow branding)
# ---------------------------------------------------------------------------
COLORS = {
    "primary": "#3B82F6",
    "secondary": "#64748B",
    "danger": "#EF4444",
    "warning": "#F59E0B",
    "success": "#10B981",
    "light": "#E2E8F0",
    "dark": "#0F172A",
}

# ---------------------------------------------------------------------------
# PDF branding
# ---------------------------------------------------------------------------
PDF_PAGE_SIZE = "LETTER"  # 8.5 x 11
PDF_MARGIN = 72  # 1 inch in points
PDF_FONT = "Helvetica"
PDF_BODY_SIZE = 10.5
PDF_H1_SIZE = 20
PDF_H2_SIZE = 15
PDF_HEADER_TEXT = "NEXFLOW"
PDF_FOOTER_RIGHT = "Confidential \u2014 Prepared by NexFlow"
PDF_CTA_EMAIL = "arjundixit@nexflowinc.com"
PDF_CTA_URL = "nexflow.io/audit"

# ---------------------------------------------------------------------------
# Scoring thresholds
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "time_to_first_review_hours": {"healthy": 4, "warning": 24},
    "pr_cycle_time_days": {"healthy": 1, "warning": 5},
    "stale_prs": {"healthy": 0, "warning": 5},
    "pr_merge_rate_pct": {"healthy": 85, "warning": 60},
    "review_cycles_avg": {"healthy": 2.0, "warning": 4.0},
    "velocity_trend_pct": {"healthy": -10, "warning": -25},
    "merges_per_eng_per_week_low": {"healthy": 1.5, "warning": 0.5},
    "merges_per_eng_per_week_high": {"healthy": 3.0, "warning": 5.0},
    "top1_concentration_pct": {"healthy": 30, "warning": 50},
    "top3_concentration_pct": {"healthy": 60, "warning": 80},
    "bus_factor": {"healthy": 3, "warning": 2},
    "workload_gini": {"healthy": 0.3, "warning": 0.6},
    "avg_pr_size_lines": {"healthy": 200, "warning": 500},
    "weekend_work_pct": {"healthy": 5, "warning": 15},
    "code_churn_rate": {"healthy": 0.3, "warning": 0.5},
}

# ---------------------------------------------------------------------------
# Scoring weights
# ---------------------------------------------------------------------------
SCORING_WEIGHTS = {
    "pr_pipeline": 0.25,
    "shipping_velocity": 0.20,
    "contributor_distribution": 0.20,
    "bottleneck_detection": 0.15,
    "workload_balance": 0.10,
    "code_health": 0.10,
}
