"""NexFlow Audit -- branded PDF report assembly using ReportLab.

Builds a multi-page engineering audit report with cover page, executive
summary, per-category sections (charts + metrics + narrative), actionable
recommendations, and a closing CTA page.  Every page carries the NexFlow
header/footer.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image,
    Table,
    TableStyle,
    PageBreak,
    HRFlowable,
    KeepTogether,
)
from reportlab.platypus import Flowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT, TA_JUSTIFY
from reportlab.lib import colors
from reportlab.lib.colors import HexColor

from config import (
    COLORS,
    PDF_MARGIN,
    PDF_FONT,
    PDF_BODY_SIZE,
    PDF_H1_SIZE,
    PDF_H2_SIZE,
    PDF_HEADER_TEXT,
    PDF_FOOTER_RIGHT,
    PDF_CTA_EMAIL,
    PDF_CTA_URL,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

_CLR_PRIMARY = HexColor(COLORS["primary"])
_CLR_SECONDARY = HexColor(COLORS["secondary"])
_CLR_DANGER = HexColor(COLORS["danger"])
_CLR_WARNING = HexColor(COLORS["warning"])
_CLR_SUCCESS = HexColor(COLORS["success"])
_CLR_LIGHT = HexColor(COLORS["light"])
_CLR_DARK = HexColor(COLORS["dark"])
_CLR_BODY = HexColor("#1E293B")
_CLR_WHITE = colors.white

_PAGE_W, _PAGE_H = letter
_CONTENT_W = _PAGE_W - 2 * PDF_MARGIN


def _status_color(status: str) -> colors.Color:
    """Return a ReportLab colour for a health status string."""
    mapping = {
        "healthy": _CLR_SUCCESS,
        "warning": _CLR_WARNING,
        "critical": _CLR_DANGER,
    }
    return mapping.get(status, _CLR_SECONDARY)


def _safe_str(value: Any, fallback: str = "N/A") -> str:
    """Convert *value* to a display string, returning *fallback* if None."""
    if value is None:
        return fallback
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _status_dot(status: str) -> str:
    """Return a coloured Unicode bullet character for a health status."""
    color_map = {
        "healthy": COLORS["success"],
        "warning": COLORS["warning"],
        "critical": COLORS["danger"],
    }
    hex_color = color_map.get(status, COLORS["secondary"])
    return f'<font color="{hex_color}">\u25cf</font>'


def _clean_narrative(text: str) -> str:
    """Strip markdown artifacts from Claude narrative text."""
    if not text:
        return text
    # Remove trailing # markers
    text = text.strip().rstrip("#").strip()
    # Remove leading # headers
    text = re.sub(r'^#{1,3}\s+', '', text, flags=re.MULTILINE)
    return text


# ---------------------------------------------------------------------------
# Custom Flowables
# ---------------------------------------------------------------------------


class ScoreCircle(Flowable):
    """Draws a score ring with a white centre and score text inside."""

    def __init__(
        self,
        score: float,
        diameter: float = 120,
        ring_width: float = 8,
    ) -> None:
        super().__init__()
        self.score = score
        self.diameter = diameter
        self.ring_width = ring_width
        self.width = diameter
        self.height = diameter

        if score >= 7.0:
            self.ring_color = _CLR_SUCCESS
        elif score >= 4.0:
            self.ring_color = _CLR_WARNING
        else:
            self.ring_color = _CLR_DANGER

    def draw(self) -> None:
        canvas = self.canv
        cx = self.diameter / 2.0
        cy = self.diameter / 2.0
        radius = self.diameter / 2.0

        # Outer filled circle (the ring colour)
        canvas.setFillColor(self.ring_color)
        canvas.setStrokeColor(self.ring_color)
        canvas.circle(cx, cy, radius, fill=1, stroke=0)

        # Inner white circle (creates the ring effect)
        inner_radius = radius - self.ring_width
        canvas.setFillColor(_CLR_WHITE)
        canvas.circle(cx, cy, inner_radius, fill=1, stroke=0)

        # Score number centred inside
        canvas.setFillColor(self.ring_color)
        canvas.setFont(f"{PDF_FONT}-Bold", 36)
        score_text = f"{self.score:.1f}"
        canvas.drawCentredString(cx, cy + 6, score_text)

        # "/10" subscript
        canvas.setFont(PDF_FONT, 14)
        canvas.setFillColor(_CLR_SECONDARY)
        canvas.drawCentredString(cx, cy - 16, "/10")


class SectionAccentBar(Flowable):
    """Draws a short coloured accent bar beneath section headings."""

    def __init__(
        self,
        bar_width: float = 60,
        bar_height: float = 3,
        color: colors.Color = _CLR_PRIMARY,
    ) -> None:
        super().__init__()
        self.bar_width = bar_width
        self.bar_height = bar_height
        self.bar_color = color
        self.width = bar_width
        self.height = bar_height + 4  # small extra spacing

    def draw(self) -> None:
        self.canv.setFillColor(self.bar_color)
        self.canv.rect(0, 0, self.bar_width, self.bar_height, fill=1, stroke=0)


class CenteredFlowable(Flowable):
    """Wraps another flowable and centres it horizontally."""

    def __init__(self, child: Flowable, available_width: float) -> None:
        super().__init__()
        self.child = child
        self.available_width = available_width

    def wrap(self, availWidth, availHeight):
        w, h = self.child.wrap(availWidth, availHeight)
        self.child_width = w
        self.child_height = h
        return self.available_width, h

    def draw(self) -> None:
        x_offset = (self.available_width - self.child_width) / 2.0
        self.child.drawOn(self.canv, x_offset, 0)


# ===================================================================
# Main builder class
# ===================================================================


class AuditPDFBuilder:
    """Assembles a branded NexFlow engineering-audit PDF."""

    def __init__(self, output_path: str, company_name: str) -> None:
        self.output_path = output_path
        self.company_name = company_name
        self.doc = SimpleDocTemplate(
            output_path,
            pagesize=letter,
            leftMargin=PDF_MARGIN,
            rightMargin=PDF_MARGIN,
            topMargin=PDF_MARGIN,
            bottomMargin=PDF_MARGIN,
        )
        self.styles = self._create_styles()
        self.story: list = []

    # ------------------------------------------------------------------
    # Styles
    # ------------------------------------------------------------------

    def _create_styles(self) -> dict[str, ParagraphStyle]:
        """Build a dict of branded ParagraphStyles."""
        base = getSampleStyleSheet()

        styles: dict[str, ParagraphStyle] = {}

        styles["Title"] = ParagraphStyle(
            "NF_Title",
            parent=base["Normal"],
            fontName=f"{PDF_FONT}-Bold",
            fontSize=28,
            textColor=_CLR_DARK,
            alignment=TA_CENTER,
            spaceAfter=6,
            leading=34,
        )

        styles["Subtitle"] = ParagraphStyle(
            "NF_Subtitle",
            parent=base["Normal"],
            fontName=PDF_FONT,
            fontSize=14,
            textColor=_CLR_SECONDARY,
            alignment=TA_CENTER,
            spaceAfter=4,
            leading=18,
        )

        styles["H1"] = ParagraphStyle(
            "NF_H1",
            parent=base["Normal"],
            fontName=f"{PDF_FONT}-Bold",
            fontSize=PDF_H1_SIZE,
            textColor=_CLR_DARK,
            alignment=TA_LEFT,
            spaceBefore=20,
            spaceAfter=4,
            leading=26,
        )

        styles["H2"] = ParagraphStyle(
            "NF_H2",
            parent=base["Normal"],
            fontName=f"{PDF_FONT}-Bold",
            fontSize=PDF_H2_SIZE,
            textColor=HexColor("#1E293B"),
            alignment=TA_LEFT,
            spaceBefore=16,
            spaceAfter=10,
            leading=20,
        )

        styles["Body"] = ParagraphStyle(
            "NF_Body",
            parent=base["Normal"],
            fontName=PDF_FONT,
            fontSize=PDF_BODY_SIZE,
            textColor=_CLR_BODY,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
            leading=15,
        )

        styles["Finding_Critical"] = ParagraphStyle(
            "NF_Finding_Critical",
            parent=styles["Body"],
            textColor=_CLR_BODY,
        )

        styles["Finding_Warning"] = ParagraphStyle(
            "NF_Finding_Warning",
            parent=styles["Body"],
            textColor=_CLR_BODY,
        )

        styles["ScoreBadge"] = ParagraphStyle(
            "NF_ScoreBadge",
            parent=base["Normal"],
            fontName=f"{PDF_FONT}-Bold",
            fontSize=36,
            alignment=TA_CENTER,
            leading=44,
        )

        styles["CTA"] = ParagraphStyle(
            "NF_CTA",
            parent=base["Normal"],
            fontName=PDF_FONT,
            fontSize=12,
            textColor=_CLR_PRIMARY,
            alignment=TA_CENTER,
            spaceAfter=6,
            leading=16,
        )

        styles["SmallCenter"] = ParagraphStyle(
            "NF_SmallCenter",
            parent=base["Normal"],
            fontName=PDF_FONT,
            fontSize=9,
            textColor=_CLR_SECONDARY,
            alignment=TA_CENTER,
            leading=12,
        )

        styles["MetricValue"] = ParagraphStyle(
            "NF_MetricValue",
            parent=base["Normal"],
            fontName=f"{PDF_FONT}-Bold",
            fontSize=14,
            alignment=TA_CENTER,
            leading=18,
        )

        styles["MetricLabel"] = ParagraphStyle(
            "NF_MetricLabel",
            parent=base["Normal"],
            fontName=PDF_FONT,
            fontSize=8,
            textColor=_CLR_SECONDARY,
            alignment=TA_CENTER,
            leading=10,
        )

        styles["H1_Center"] = ParagraphStyle(
            "NF_H1_Center",
            parent=base["Normal"],
            fontName=f"{PDF_FONT}-Bold",
            fontSize=PDF_H1_SIZE,
            textColor=_CLR_DARK,
            alignment=TA_CENTER,
            spaceBefore=20,
            spaceAfter=10,
            leading=26,
        )

        styles["SubtitleCTA"] = ParagraphStyle(
            "NF_SubtitleCTA",
            parent=base["Normal"],
            fontName=PDF_FONT,
            fontSize=12,
            textColor=_CLR_SECONDARY,
            alignment=TA_CENTER,
            spaceAfter=6,
            leading=16,
        )

        return styles

    # ------------------------------------------------------------------
    # Header / Footer
    # ------------------------------------------------------------------

    def _header_footer(self, canvas, doc) -> None:
        """Draw the branded header and footer on every page."""
        canvas.saveState()

        # -- Top banner bar on first page --
        if doc.page == 1:
            canvas.setFillColor(_CLR_PRIMARY)
            canvas.rect(0, _PAGE_H - 24, _PAGE_W, 24, fill=1, stroke=0)

        # -- Header --
        canvas.setFont(f"{PDF_FONT}-Bold", 9)
        canvas.setFillColor(_CLR_PRIMARY)
        canvas.drawString(PDF_MARGIN, _PAGE_H - 40, PDF_HEADER_TEXT)

        # Company name on the right side of header
        canvas.setFont(PDF_FONT, 8)
        canvas.setFillColor(_CLR_SECONDARY)
        canvas.drawRightString(
            _PAGE_W - PDF_MARGIN, _PAGE_H - 40, self.company_name
        )

        # Thin horizontal rule beneath header
        canvas.setStrokeColor(_CLR_LIGHT)
        canvas.setLineWidth(0.5)
        canvas.line(
            PDF_MARGIN, _PAGE_H - 48, _PAGE_W - PDF_MARGIN, _PAGE_H - 48
        )

        # -- Footer --
        canvas.setFont(PDF_FONT, 8)
        canvas.setFillColor(_CLR_SECONDARY)

        # Page number centered
        page_num_text = f"Page {doc.page}"
        canvas.drawCentredString(_PAGE_W / 2.0, 30, page_num_text)

        # Confidential notice right-aligned
        canvas.drawRightString(_PAGE_W - PDF_MARGIN, 30, PDF_FOOTER_RIGHT)

        canvas.restoreState()

    # ------------------------------------------------------------------
    # Section header helper (H1 + accent bar)
    # ------------------------------------------------------------------

    def _add_section_header(self, title: str) -> None:
        """Append an H1 heading followed by a coloured accent bar."""
        self.story.append(Paragraph(title, self.styles["H1"]))
        self.story.append(SectionAccentBar(bar_width=60, bar_height=3, color=_CLR_PRIMARY))
        self.story.append(Spacer(1, 0.15 * inch))

    # ------------------------------------------------------------------
    # Cover page
    # ------------------------------------------------------------------

    def add_cover_page(self, health_score: float, date_str: str) -> None:
        """Add the branded cover page with company name and health score."""
        self.story.append(Spacer(1, 1.8 * inch))

        # Company name
        self.story.append(
            Paragraph(self.company_name, self.styles["Title"])
        )
        self.story.append(Spacer(1, 0.15 * inch))

        # Audit title
        self.story.append(
            Paragraph("90-Day Engineering Audit", self.styles["Subtitle"])
        )
        self.story.append(Spacer(1, 0.05 * inch))

        # Date
        self.story.append(
            Paragraph(date_str, self.styles["Subtitle"])
        )
        self.story.append(Spacer(1, 0.25 * inch))

        # Thin horizontal rule between title area and score
        self.story.append(
            HRFlowable(
                width="40%",
                thickness=0.5,
                color=_CLR_LIGHT,
                spaceAfter=0.25 * inch,
                spaceBefore=0,
                hAlign="CENTER",
            )
        )

        # Health score circle -- centred
        score_circle = ScoreCircle(health_score, diameter=120, ring_width=8)
        centered_circle = CenteredFlowable(score_circle, _CONTENT_W)
        self.story.append(centered_circle)
        self.story.append(Spacer(1, 0.1 * inch))

        self.story.append(
            Paragraph("Health Score", self.styles["Subtitle"])
        )
        self.story.append(Spacer(1, 1.2 * inch))

        # Prepared by
        self.story.append(
            Paragraph("Prepared by NexFlow", self.styles["SmallCenter"])
        )

        self.story.append(PageBreak())

    # ------------------------------------------------------------------
    # Executive Summary
    # ------------------------------------------------------------------

    def add_executive_summary(
        self,
        narrative: dict,
        score: float,
        score_breakdown: dict,
    ) -> None:
        """Executive summary with narrative, score table, and top findings."""
        self._add_section_header("Executive Summary")

        # Narrative paragraph
        summary_text = narrative.get("executive_summary", "")
        summary_text = _clean_narrative(summary_text)
        if summary_text:
            self.story.append(Paragraph(summary_text, self.styles["Body"]))
            self.story.append(Spacer(1, 0.25 * inch))

        # ---- Score breakdown table ----
        self.story.append(
            Paragraph("Score Breakdown", self.styles["H2"])
        )

        category_labels = {
            "pr_pipeline": "PR Pipeline",
            "shipping_velocity": "Shipping Velocity",
            "contributor_distribution": "Team Distribution",
            "bottleneck_detection": "Bottleneck Detection",
            "workload_balance": "Workload Balance",
            "code_health": "Code Health",
        }

        table_data = [["Category", "Score", "Rating"]]
        row_colors: list[colors.Color] = []
        row_statuses: list[str] = []

        for cat_key, label in category_labels.items():
            info = score_breakdown.get(cat_key, {})
            cat_score = info.get("score", 0.0)
            if cat_score >= 7.0:
                status = "healthy"
            elif cat_score >= 4.0:
                status = "warning"
            else:
                status = "critical"
            row_colors.append(_status_color(status))
            row_statuses.append(status)
            dot = _status_dot(status)
            table_data.append([
                f"    {label}",
                f"{cat_score:.1f}/10",
                f"{dot} {status.capitalize()}",
            ])

        col_widths = [2.5 * inch, 1.4 * inch, 1.2 * inch]
        score_table = Table(table_data, colWidths=col_widths)

        style_cmds: list = [
            ("BACKGROUND", (0, 0), (-1, 0), _CLR_DARK),
            ("TEXTCOLOR", (0, 0), (-1, 0), _CLR_WHITE),
            ("FONTNAME", (0, 0), (-1, 0), f"{PDF_FONT}-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ALIGN", (1, 0), (1, -1), "CENTER"),
            ("ALIGN", (2, 0), (2, -1), "LEFT"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, _CLR_LIGHT),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 1), (0, -1), 8),
        ]

        # Alternating row shading
        for idx in range(1, len(table_data)):
            bg = HexColor("#FAFBFC") if idx % 2 == 0 else _CLR_WHITE
            style_cmds.append(("BACKGROUND", (0, idx), (-1, idx), bg))

        # Colour the score cells per-row
        for idx, clr in enumerate(row_colors, start=1):
            style_cmds.append(("TEXTCOLOR", (1, idx), (1, idx), clr))

        score_table.setStyle(TableStyle(style_cmds))
        self.story.append(score_table)
        self.story.append(Spacer(1, 0.25 * inch))

        # ---- Top 3 Critical Findings ----
        top_problems = narrative.get("top_3_problems", [])
        if top_problems:
            self.story.append(
                Paragraph("Top 3 Critical Findings", self.styles["H2"])
            )
            for i, problem in enumerate(top_problems, 1):
                if isinstance(problem, dict):
                    title = problem.get("title", f"Finding {i}")
                    body_parts = []
                    if problem.get("cost"):
                        body_parts.append(f"<b>Impact:</b> {problem['cost']}")
                    if problem.get("metric"):
                        body_parts.append(
                            f"<b>Metric:</b> {problem['metric']}"
                        )
                    if problem.get("description"):
                        body_parts.append(problem["description"])
                    body = "<br/>".join(body_parts) if body_parts else ""
                else:
                    title = f"Finding {i}"
                    body = str(problem)

                self._add_callout_box(title, body, severity="critical")

        self.story.append(PageBreak())

    # ------------------------------------------------------------------
    # Section builders
    # ------------------------------------------------------------------

    def add_pr_pipeline_section(
        self, metrics: dict, narrative: dict, charts: dict
    ) -> None:
        """PR Pipeline Health section."""
        self._add_section_header("PR Pipeline Health")

        # Key metrics row
        self.story.append(Spacer(1, 0.15 * inch))
        self._add_metric_table([
            (
                "Avg Cycle Time",
                f"{_safe_str(metrics.get('pr_cycle_time_days'))} days",
                self._classify_value(
                    metrics.get("pr_cycle_time_days"), 1, 5
                ),
            ),
            (
                "Time to First Review",
                f"{_safe_str(metrics.get('time_to_first_review_hours'))} hrs",
                self._classify_value(
                    metrics.get("time_to_first_review_hours"), 4, 24
                ),
            ),
            (
                "Stale PRs",
                _safe_str(metrics.get("stale_prs")),
                self._classify_value(metrics.get("stale_prs"), 0, 5),
            ),
            (
                "Merge Rate",
                f"{_safe_str(metrics.get('pr_merge_rate_pct'))}%",
                self._classify_value(
                    metrics.get("pr_merge_rate_pct"),
                    85,
                    60,
                    higher_better=True,
                ),
            ),
        ])
        self.story.append(Spacer(1, 0.25 * inch))

        # Charts
        self._add_chart(charts.get("cycle_time_distribution", ""))
        self._add_chart(charts.get("review_wait_by_repo", ""))

        # Narrative interpretation
        interp = narrative.get(
            "pr_pipeline", narrative.get("pr_pipeline_interpretation", "")
        )
        interp = _clean_narrative(interp)
        if interp:
            self.story.append(Paragraph(interp, self.styles["Body"]))

        self.story.append(Spacer(1, 0.35 * inch))
        self.story.append(PageBreak())

    def add_shipping_velocity_section(
        self, metrics: dict, narrative: dict, charts: dict
    ) -> None:
        """Shipping Velocity section."""
        self._add_section_header("Shipping Velocity")

        # Charts first
        self._add_chart(charts.get("weekly_merge_trend", ""))
        self._add_chart(charts.get("deploy_day_distribution", ""))

        # Key metrics
        acceleration = metrics.get("acceleration", "N/A")
        accel_status = (
            "healthy"
            if acceleration == "accelerating"
            else "critical"
            if acceleration == "decelerating"
            else "warning"
        )
        self.story.append(Spacer(1, 0.15 * inch))
        self._add_metric_table([
            (
                "Velocity Trend",
                f"{_safe_str(metrics.get('velocity_trend_pct'))}%",
                self._classify_value(
                    metrics.get("velocity_trend_pct"),
                    -10,
                    -25,
                    higher_better=True,
                ),
            ),
            (
                "Merges/Eng/Week",
                _safe_str(metrics.get("merges_per_engineer_per_week")),
                "healthy"
                if 1.5
                <= (metrics.get("merges_per_engineer_per_week") or 0)
                <= 3.0
                else "warning",
            ),
            (
                "Acceleration",
                acceleration.capitalize(),
                accel_status,
            ),
        ])
        self.story.append(Spacer(1, 0.25 * inch))

        # Narrative
        interp = narrative.get(
            "shipping_velocity",
            narrative.get("shipping_velocity_interpretation", ""),
        )
        interp = _clean_narrative(interp)
        if interp:
            self.story.append(Paragraph(interp, self.styles["Body"]))

        self.story.append(Spacer(1, 0.35 * inch))
        self.story.append(PageBreak())

    def add_team_distribution_section(
        self, metrics: dict, narrative: dict, charts: dict
    ) -> None:
        """Team Distribution section."""
        self._add_section_header("Team Distribution")

        # Charts
        self._add_chart(charts.get("commits_per_contributor", ""))
        self._add_chart(charts.get("bus_factor", ""))

        # Key metrics
        self.story.append(Spacer(1, 0.15 * inch))
        self._add_metric_table([
            (
                "Bus Factor",
                _safe_str(metrics.get("bus_factor")),
                self._classify_value(
                    metrics.get("bus_factor"), 3, 2, higher_better=True
                ),
            ),
            (
                "Gini Coefficient",
                _safe_str(metrics.get("workload_gini")),
                self._classify_value(metrics.get("workload_gini"), 0.3, 0.6),
            ),
            (
                "Top Contributor %",
                f"{_safe_str(metrics.get('top1_pct'))}%",
                self._classify_value(metrics.get("top1_pct"), 30, 50),
            ),
        ])
        self.story.append(Spacer(1, 0.25 * inch))

        # Narrative
        interp = narrative.get(
            "contributor_distribution",
            narrative.get("team_distribution_interpretation", ""),
        )
        interp = _clean_narrative(interp)
        if interp:
            self.story.append(Paragraph(interp, self.styles["Body"]))

        self.story.append(Spacer(1, 0.35 * inch))
        self.story.append(PageBreak())

    def add_bottleneck_section(
        self, metrics: dict, narrative: dict, charts: dict
    ) -> None:
        """Bottleneck Map section."""
        self._add_section_header("Bottleneck Map")

        # Chart
        self._add_chart(charts.get("repo_bottleneck", ""))

        # Single-owner repo warnings
        single_owners = metrics.get("single_owner_repos", [])
        if single_owners:
            self.story.append(
                Paragraph("Single-Owner Repository Flags", self.styles["H2"])
            )
            for item in single_owners:
                if isinstance(item, (list, tuple)) and len(item) >= 3:
                    repo_name, owner_login, owner_pct = (
                        item[0],
                        item[1],
                        item[2],
                    )
                    self._add_callout_box(
                        f"{repo_name}",
                        f"<b>{owner_login}</b> owns <b>{owner_pct:.0f}%</b> "
                        f"of commits. This creates single-point-of-failure "
                        f"risk.",
                        severity="warning",
                    )
                elif isinstance(item, dict):
                    self._add_callout_box(
                        item.get("repo", "Unknown repo"),
                        f"<b>{item.get('owner', 'N/A')}</b> owns "
                        f"<b>{item.get('pct', 0):.0f}%</b> of commits.",
                        severity="warning",
                    )

        # Narrative
        interp = narrative.get(
            "bottleneck_detection",
            narrative.get("bottleneck_interpretation", ""),
        )
        interp = _clean_narrative(interp)
        if interp:
            self.story.append(Paragraph(interp, self.styles["Body"]))

        self.story.append(Spacer(1, 0.35 * inch))
        self.story.append(PageBreak())

    def add_workload_section(
        self, metrics: dict, narrative: dict, charts: dict
    ) -> None:
        """Workload Balance section."""
        self._add_section_header("Workload Balance")

        # Chart
        self._add_chart(charts.get("review_load", ""))

        # Key metrics
        after_hours = metrics.get("after_hours_ratio")
        after_hours_pct = (
            f"{after_hours * 100:.1f}%"
            if after_hours is not None
            else "N/A"
        )
        self.story.append(Spacer(1, 0.15 * inch))
        self._add_metric_table([
            (
                "After-Hours Ratio",
                after_hours_pct,
                self._classify_value(
                    (after_hours or 0) * 100, 25, 40
                ),
            ),
            (
                "Weekend Work",
                f"{_safe_str(metrics.get('weekend_work_pct'))}%",
                self._classify_value(
                    metrics.get("weekend_work_pct"), 5, 15
                ),
            ),
            (
                "Review Concentration",
                f"{_safe_str(metrics.get('review_concentration'))}%",
                self._classify_value(
                    metrics.get("review_concentration"), 30, 50
                ),
            ),
        ])
        self.story.append(Spacer(1, 0.25 * inch))

        # Narrative
        interp = narrative.get(
            "workload_balance",
            narrative.get("workload_interpretation", ""),
        )
        interp = _clean_narrative(interp)
        if interp:
            self.story.append(Paragraph(interp, self.styles["Body"]))

        self.story.append(Spacer(1, 0.35 * inch))
        self.story.append(PageBreak())

    # ------------------------------------------------------------------
    # Recommendations
    # ------------------------------------------------------------------

    def add_recommendations(self, recommendations: list[str]) -> None:
        """Numbered list of actionable recommendations."""
        self._add_section_header("Recommendations")

        primary_hex = COLORS["primary"]

        if not recommendations:
            self.story.append(
                Paragraph(
                    "No specific recommendations generated for this report.",
                    self.styles["Body"],
                )
            )
        else:
            for idx, rec in enumerate(recommendations, 1):
                # Clean markdown artifacts from recommendation text
                rec_cleaned = _clean_narrative(rec)
                # Convert markdown bold/italic to ReportLab HTML tags
                rec_cleaned = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', rec_cleaned)
                rec_cleaned = re.sub(r'\*(.+?)\*', r'<i>\1</i>', rec_cleaned)
                # Build recommendation text with coloured bold number
                rec_text = (
                    f'<font color="{primary_hex}"><b>{idx}.</b></font>'
                    f"  {rec_cleaned}"
                )
                rec_para = Paragraph(rec_text, self.styles["Body"])

                # Wrap in a subtle card-like table
                card = Table(
                    [[rec_para]],
                    colWidths=[_CONTENT_W - 16],
                )
                card.setStyle(
                    TableStyle([
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 10),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                        ("LEFTPADDING", (0, 0), (-1, -1), 12),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                        ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F8FAFC")),
                        ("BOX", (0, 0), (-1, -1), 0.5, _CLR_LIGHT),
                        ("ROUNDEDCORNERS", [8, 8, 8, 8]),
                    ])
                )
                self.story.append(card)
                self.story.append(Spacer(1, 0.12 * inch))

        self.story.append(Spacer(1, 0.35 * inch))
        self.story.append(PageBreak())

    # ------------------------------------------------------------------
    # CTA page
    # ------------------------------------------------------------------

    def add_cta_page(self) -> None:
        """Closing call-to-action page."""
        self.story.append(Spacer(1, 2.5 * inch))

        self.story.append(
            Paragraph(
                "See Your Full Engineering Picture",
                self.styles["H1_Center"],
            )
        )
        self.story.append(Spacer(1, 0.1 * inch))

        # Subtitle
        self.story.append(
            Paragraph(
                "Schedule a 15-minute walkthrough",
                self.styles["SubtitleCTA"],
            )
        )
        self.story.append(Spacer(1, 0.25 * inch))

        cta_body = (
            "This is a snapshot of your public repos. NexFlow runs this "
            "across your private repos, live, and delivers a weekly "
            "briefing. Want to see what that looks like?"
        )
        self.story.append(Paragraph(cta_body, self.styles["Body"]))
        self.story.append(Spacer(1, 0.35 * inch))

        # Thin horizontal rule above contact links
        self.story.append(
            HRFlowable(
                width="60%",
                thickness=0.5,
                color=_CLR_LIGHT,
                spaceAfter=0.25 * inch,
                spaceBefore=0,
                hAlign="CENTER",
            )
        )

        primary_hex = COLORS["primary"]
        self.story.append(
            Paragraph(
                f'<a href="mailto:{PDF_CTA_EMAIL}" '
                f'color="{primary_hex}">{PDF_CTA_EMAIL}</a>'
                f"&nbsp;&nbsp;|&nbsp;&nbsp;"
                f'<a href="https://{PDF_CTA_URL}" '
                f'color="{primary_hex}">{PDF_CTA_URL}</a>',
                self.styles["CTA"],
            )
        )

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self) -> None:
        """Render the story into the PDF file."""
        logger.info("Building PDF report -> %s", self.output_path)
        self.doc.build(
            self.story,
            onFirstPage=self._header_footer,
            onLaterPages=self._header_footer,
        )
        logger.info("PDF report written successfully.")

    # ------------------------------------------------------------------
    # Reusable internal helpers
    # ------------------------------------------------------------------

    def _add_chart(
        self,
        chart_path: str,
        width: float = 6.5 * inch,
        height: float = 3.5 * inch,
    ) -> None:
        """Insert a chart image if the file exists, else a placeholder note.

        Uses PIL to read the actual image dimensions and scales
        proportionally to fit within the content width.  Adds a subtle
        light gray border around the image.
        """
        if chart_path and os.path.isfile(chart_path):
            try:
                from PIL import Image as PILImage

                with PILImage.open(chart_path) as pil_img:
                    img_w, img_h = pil_img.size
            except Exception:
                img_w, img_h = None, None

            if img_w and img_h:
                aspect = img_h / img_w
                display_w = min(float(width), _CONTENT_W)
                display_h = display_w * aspect
                # If the computed height exceeds a reasonable maximum,
                # scale down from the height side instead.
                max_h = float(height)
                if display_h > max_h:
                    display_h = max_h
                    display_w = display_h / aspect
            else:
                display_w = min(float(width), _CONTENT_W)
                display_h = float(height)

            img = Image(chart_path, width=display_w, height=display_h)
            img.hAlign = "CENTER"

            # Wrap chart in a table to add a subtle border
            chart_table = Table(
                [[img]],
                colWidths=[display_w + 4],
                rowHeights=[display_h + 4],
            )
            chart_table.setStyle(
                TableStyle([
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("BOX", (0, 0), (-1, -1), 0.5, HexColor("#D1D5DB")),
                    ("TOPPADDING", (0, 0), (-1, -1), 2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                    ("LEFTPADDING", (0, 0), (-1, -1), 2),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 2),
                ])
            )
            chart_table.hAlign = "CENTER"
            self.story.append(KeepTogether([chart_table, Spacer(1, 0.2 * inch)]))
        else:
            self.story.append(
                Paragraph(
                    "<i>[Chart not available]</i>",
                    self.styles["SmallCenter"],
                )
            )
            self.story.append(Spacer(1, 0.15 * inch))

    def _add_metric_table(
        self, metrics_list: list[tuple[str, str, str]]
    ) -> None:
        """Render a horizontal summary of key metrics as individual cards.

        Each metric gets a coloured status dot, white background, and
        subtle vertical separators between cells.

        Parameters
        ----------
        metrics_list:
            List of ``(label, value, status)`` tuples where *status* is one of
            ``"healthy"``, ``"warning"``, or ``"critical"``.
        """
        if not metrics_list:
            return

        n = len(metrics_list)
        col_width = _CONTENT_W / n

        # Build three rows: status dot on top, value in middle, label below
        dot_cells: list = []
        value_cells: list = []
        label_cells: list = []

        color_map = {
            "healthy": COLORS["success"],
            "warning": COLORS["warning"],
            "critical": COLORS["danger"],
        }

        for label, value, status in metrics_list:
            hex_clr = color_map.get(status, COLORS["secondary"])
            dot_para = Paragraph(
                f'<font color="{hex_clr}" size="10">\u25cf</font>',
                ParagraphStyle(
                    "dot_tmp",
                    alignment=TA_CENTER,
                    fontSize=10,
                    leading=12,
                ),
            )
            val_para = Paragraph(
                f'<font color="{hex_clr}">{value}</font>',
                self.styles["MetricValue"],
            )
            lbl_para = Paragraph(label, self.styles["MetricLabel"])
            dot_cells.append(dot_para)
            value_cells.append(val_para)
            label_cells.append(lbl_para)

        table = Table(
            [dot_cells, value_cells, label_cells],
            colWidths=[col_width] * n,
        )

        style_cmds: list = [
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("LINEBELOW", (0, 1), (-1, 1), 0.5, _CLR_LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.5, _CLR_LIGHT),
            ("BACKGROUND", (0, 0), (-1, -1), _CLR_WHITE),
        ]

        # Add vertical separators between metrics (skip the first column)
        for col_idx in range(1, n):
            style_cmds.append(
                ("LINEBEFORE", (col_idx, 0), (col_idx, -1), 0.5, _CLR_LIGHT)
            )

        table.setStyle(TableStyle(style_cmds))
        self.story.append(KeepTogether([table]))

    def _add_callout_box(
        self, title: str, body: str, severity: str = "critical"
    ) -> None:
        """Render a bordered callout box with a coloured left border.

        Parameters
        ----------
        title:
            Bold heading inside the callout.
        body:
            Body text (may contain simple HTML markup).
        severity:
            ``"critical"`` for red border, ``"warning"`` for amber border.
        """
        border_color = (
            _CLR_DANGER if severity == "critical" else _CLR_WARNING
        )
        bg_color = (
            HexColor("#FEF2F2")
            if severity == "critical"
            else HexColor("#FFFBEB")
        )

        content_parts: list = []
        if title:
            content_parts.append(
                Paragraph(f"<b>{title}</b>", self.styles["Body"])
            )
        if body:
            content_parts.append(
                Paragraph(body, self.styles["Body"])
            )

        # Use a single-cell table to simulate a bordered box
        inner_table = Table(
            [[content_parts]],
            colWidths=[_CONTENT_W - 16],
        )
        inner_table.setStyle(
            TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 14),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("BACKGROUND", (0, 0), (-1, -1), bg_color),
                ("LINEBEFORE", (0, 0), (0, -1), 3, border_color),
            ])
        )
        self.story.append(inner_table)
        self.story.append(Spacer(1, 0.15 * inch))

    @staticmethod
    def _classify_value(
        value: Any,
        healthy_threshold: float,
        warning_threshold: float,
        higher_better: bool = False,
    ) -> str:
        """Quick classification of a single value for display colouring."""
        if value is None:
            return "warning"
        val = float(value)
        if higher_better:
            if val >= healthy_threshold:
                return "healthy"
            if val >= warning_threshold:
                return "warning"
            return "critical"
        else:
            if val <= healthy_threshold:
                return "healthy"
            if val <= warning_threshold:
                return "warning"
            return "critical"


# ===================================================================
# Public entry point
# ===================================================================


def build_report(
    output_path: str,
    company_name: str,
    data: dict,
    all_metrics: dict,
    health_score: float,
    score_breakdown: dict,
    narrative: dict,
    charts: dict,
    date_str: str,
) -> str:
    """Assemble and write the full audit PDF.

    Parameters
    ----------
    output_path:
        Filesystem path for the generated PDF file.
    company_name:
        Organisation name displayed on the cover page.
    data:
        Raw normalised data (not directly used here but passed for future use).
    all_metrics:
        Dict keyed by category (``pr_pipeline``, ``shipping_velocity``, etc.)
        with each value being the metrics dict for that category.
    health_score:
        Composite health score (1-10).
    score_breakdown:
        Per-category score breakdown as returned by
        ``scoring.compute_health_score()``.
    narrative:
        Dict with Claude-generated narrative sections including
        ``executive_summary``, ``top_3_problems``, ``recommendations``,
        and per-category interpretation strings.
    charts:
        Dict mapping chart names to filesystem paths of generated PNG files.
    date_str:
        Human-readable date string for the cover page.

    Returns
    -------
    str
        The *output_path* after the PDF has been written.
    """
    builder = AuditPDFBuilder(output_path, company_name)

    builder.add_cover_page(health_score, date_str)
    builder.add_executive_summary(narrative, health_score, score_breakdown)
    builder.add_pr_pipeline_section(
        all_metrics.get("pr_pipeline", {}), narrative, charts
    )
    builder.add_shipping_velocity_section(
        all_metrics.get("shipping_velocity", {}), narrative, charts
    )
    builder.add_team_distribution_section(
        all_metrics.get("contributor_distribution", {}), narrative, charts
    )
    builder.add_bottleneck_section(
        all_metrics.get("bottleneck_detection", {}), narrative, charts
    )
    builder.add_workload_section(
        all_metrics.get("workload_balance", {}), narrative, charts
    )
    builder.add_recommendations(narrative.get("recommendations", []))
    builder.add_cta_page()
    builder.build()

    return output_path
