"""Pure Altair chart builders reading directly from verified ComputedMetrics."""

from __future__ import annotations

from typing import Any

import altair as alt

from talent_scout.schemas import (
    CompensationMetrics,
    DemandMetrics,
    SeniorityMetrics,
    SkillMetrics,
)

# Palette anchored to dark charcoal canvas (#121213 / #18181B) and reference screens
_ACCENT_TEAL = "#0D9488"
_BRIGHT_TEAL = "#14B8A6"
_MID_TEAL = "#115E59"
_COBALT_BLUE = "#1D549F"
_BRIGHT_COBALT = "#2563EB"
_AMBER = "#D4A359"
_SLATE = "#94A3B8"
_MUTED_GRAY = "#64748B"
_RULE_DARK = "#27272A"
_GRID_DARK = "#222226"
_AXIS_TEXT = "#A1A1AA"
_INK_LIGHT = "#F4F4F5"
_LABEL_LIGHT = "#E4E4E7"


def _fmt_currency(value: float | None, currency: str | None) -> str:
    if value is None:
        return "N/A"
    cur = (currency or "").strip().upper()
    prefix = f"{cur} " if cur else ""
    return f"{prefix}{value:,.0f}"


def _apply_dark_theme(chart: alt.Chart | alt.LayerChart) -> alt.Chart | alt.LayerChart:
    """Apply clean dark-mode transparency, hairline ticks, and legible labels."""
    return (
        chart.configure(background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor=_AXIS_TEXT,
            titleColor=_AXIS_TEXT,
            domainColor=_RULE_DARK,
            tickColor=_RULE_DARK,
            gridColor=_GRID_DARK,
            gridDash=[2, 3],
        )
        .configure_legend(
            labelColor=_LABEL_LIGHT,
            titleColor=_AXIS_TEXT,
        )
    )


def _build_pct_bar_chart(
    rows: list[dict[str, Any]],
    *,
    category_field: str,
    category_title: str,
    denom: int,
    color: str = _ACCENT_TEAL,
) -> alt.Chart:
    """Shared horizontal percentage bar chart builder preserving explicit order and denominator."""
    max_pct = max((r["Percentage"] for r in rows), default=10.0)
    x_max = max(14.0, round(max_pct * 1.28, 1))
    if max_pct <= 100.0:
        x_max = min(118.0, x_max)
    x_axis = (
        alt.Axis(
            title=f"% of {denom} analyzed postings",
            values=[0, 25, 50, 75, 100],
            gridColor=_GRID_DARK,
            labelColor=_AXIS_TEXT,
            titleColor=_AXIS_TEXT,
        )
        if max_pct > 75.0
        else alt.Axis(
            title=f"% of {denom} analyzed postings",
            gridColor=_GRID_DARK,
            labelColor=_AXIS_TEXT,
            titleColor=_AXIS_TEXT,
        )
    )
    order = [r[category_field] for r in rows]
    data = alt.Data(values=rows)

    bars = (
        alt.Chart(data)
        .mark_bar(color=color, cornerRadiusEnd=5, height=16)
        .encode(
            y=alt.Y(
                f"{category_field}:N",
                sort=order,
                axis=alt.Axis(
                    title=None,
                    labelLimit=240,
                    labelFontSize=12,
                    labelColor=_LABEL_LIGHT,
                ),
            ),
            x=alt.X(
                "Percentage:Q",
                scale=alt.Scale(domain=[0, x_max]),
                axis=x_axis,
            ),
            tooltip=[
                alt.Tooltip(f"{category_field}:N", title=category_title),
                alt.Tooltip("Postings:Q", title="Postings"),
                alt.Tooltip("Denominator:Q", title="Analyzed denominator"),
                alt.Tooltip("Percentage:Q", title="% of analyzed", format=".1f"),
            ],
        )
    )
    labels = (
        alt.Chart(data)
        .mark_text(align="left", baseline="middle", dx=8, fontSize=11, color=_LABEL_LIGHT)
        .encode(
            y=alt.Y(f"{category_field}:N", sort=order),
            x=alt.X("Percentage:Q"),
            text=alt.Text("Label:N"),
        )
    )
    height = max(130, len(rows) * 32 + 34)
    return _apply_dark_theme((bars + labels).properties(height=height))


def build_skills_bar_chart(skill_metrics: SkillMetrics, *, limit: int = 10) -> alt.Chart | None:
    """Horizontal bar chart of top normalized skills showing exact denominator and %."""
    if not skill_metrics.skills or skill_metrics.denominator_analyzed_count <= 0:
        return None

    denom = skill_metrics.denominator_analyzed_count
    rows: list[dict[str, Any]] = [
        {
            "Skill": sk.skill,
            "Postings": sk.posting_count,
            "Percentage": sk.percentage_of_analyzed,
            "Denominator": denom,
            "Label": f"{sk.posting_count}/{denom} ({sk.percentage_of_analyzed:.0f}%)",
        }
        for sk in skill_metrics.skills[:limit]
    ]
    return _build_pct_bar_chart(
        rows,
        category_field="Skill",
        category_title="Skill",
        denom=denom,
        color=_ACCENT_TEAL,
    )


def build_seniority_bar_chart(
    seniority: SeniorityMetrics | None,
    *,
    limit: int = 10,
) -> alt.Chart | None:
    """Horizontal bar chart of observed seniority categories when verified evidence exists."""
    if (
        seniority is None
        or not seniority.has_evidence
        or seniority.denominator_count <= 0
        or not seniority.distribution
    ):
        return None

    denom = seniority.denominator_count
    rows: list[dict[str, Any]] = [
        {
            "Level": b.label,
            "Postings": b.posting_count,
            "Percentage": b.percentage_of_analyzed,
            "Denominator": denom,
            "Label": f"{b.posting_count}/{denom} ({b.percentage_of_analyzed:.1f}%)",
        }
        for b in seniority.distribution[:limit]
    ]
    return _build_pct_bar_chart(
        rows,
        category_field="Level",
        category_title="Seniority level",
        denom=denom,
        color=_ACCENT_TEAL,
    )


def build_experience_matching_donut_chart(
    seniority: SeniorityMetrics | None,
) -> alt.Chart | None:
    """Donut chart summarizing experience matching coverage and reconciling to denominator_count."""
    if seniority is None or not seniority.has_evidence or seniority.denominator_count <= 0:
        return None

    denom = seniority.denominator_count
    if seniority.is_targeted_scope:
        other_non_conflicting = max(
            0, seniority.other_explicit_level_count - seniority.conflicting_count
        )
        raw_buckets = [
            (
                f"Confirmed ({seniority.requested_scope_label})",
                seniority.confirmed_match_count,
                _ACCENT_TEAL,
            ),
            ("Experience unknown", seniority.unknown_experience_count, _SLATE),
            ("Conflicting experience", seniority.conflicting_count, _AMBER),
            ("Other explicit levels", other_non_conflicting, _MUTED_GRAY),
        ]
    else:
        explicit_cnt = max(0, denom - seniority.unknown_experience_count)
        raw_buckets = [
            ("Explicit seniority / years", explicit_cnt, _ACCENT_TEAL),
            ("Experience unknown", seniority.unknown_experience_count, _SLATE),
        ]

    rows: list[dict[str, Any]] = []
    for label, count, color in raw_buckets:
        if count > 0:
            pct = round((count / denom) * 100.0, 1)
            rows.append(
                {
                    "Category": label,
                    "Count": count,
                    "Percent": pct,
                    "Color": color,
                    "Share": f"{count}/{denom} ({pct:.1f}%)",
                    "CenterTotal": str(denom),
                    "CenterLabel": "Analyzed",
                }
            )
    if not rows:
        return None

    domain = [r["Category"] for r in rows]
    palette = [r["Color"] for r in rows]
    data = alt.Data(values=rows)

    ring = (
        alt.Chart(data)
        .mark_arc(innerRadius=44, outerRadius=66, stroke="#121213", strokeWidth=2)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(domain=domain, range=palette),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Category:N", title="Coverage"),
                alt.Tooltip("Share:N", title="Postings"),
            ],
        )
    )
    center_num = (
        alt.Chart(data)
        .transform_window(row_num="row_number()")
        .transform_filter("datum.row_num == 1")
        .mark_text(fontSize=22, fontWeight="bold", color=_INK_LIGHT, dy=-5)
        .encode(text="CenterTotal:N")
    )
    center_lbl = (
        alt.Chart(data)
        .transform_window(row_num="row_number()")
        .transform_filter("datum.row_num == 1")
        .mark_text(fontSize=11, color=_AXIS_TEXT, dy=13)
        .encode(text="CenterLabel:N")
    )
    return _apply_dark_theme((ring + center_num + center_lbl).properties(height=165))


def build_compensation_range_chart(comp: CompensationMetrics) -> alt.Chart | None:
    """Range chart visualizing actual P25, median, P75, and observed min-max (zero invented bins)."""
    if comp.usable_disclosed_count <= 0 or comp.median_annual is None:
        return None

    cur = (comp.target_currency or "").strip().upper()
    median_v = comp.median_annual
    p25_v = comp.p25_annual if comp.p25_annual is not None else median_v
    p75_v = comp.p75_annual if comp.p75_annual is not None else median_v
    min_v = comp.min_annual if comp.min_annual is not None else p25_v
    max_v = comp.max_annual if comp.max_annual is not None else p75_v

    span = max(max_v - min_v, max_v * 0.25, 1.0)
    low_pad = max(0.0, round(min_v - span * 0.30, 2))
    high_pad = round(max_v + span * 0.30, 2)
    if low_pad >= high_pad:
        high_pad = low_pad + 100.0

    band_row = [
        {
            "Series": "Annual compensation",
            "Min": min_v,
            "P25": p25_v,
            "Median": median_v,
            "P75": p75_v,
            "Max": max_v,
            "Sample": f"{comp.usable_disclosed_count}/{comp.total_relevant_postings}",
            "MinLabel": _fmt_currency(min_v, cur),
            "P25Label": _fmt_currency(p25_v, cur),
            "MedianLabel": _fmt_currency(median_v, cur),
            "P75Label": _fmt_currency(p75_v, cur),
            "MaxLabel": _fmt_currency(max_v, cur),
        }
    ]
    marker_rows = [
        {
            "Series": "Annual compensation",
            "Stat": "P25",
            "Value": p25_v,
            "Display": f"P25: {_fmt_currency(p25_v, cur)}",
        },
        {
            "Series": "Annual compensation",
            "Stat": "Median",
            "Value": median_v,
            "Display": f"Median: {_fmt_currency(median_v, cur)}",
        },
        {
            "Series": "Annual compensation",
            "Stat": "P75",
            "Value": p75_v,
            "Display": f"P75: {_fmt_currency(p75_v, cur)}",
        },
    ]
    # Avoid overlapping labels when sample=1 collapses quartiles to identical values
    if comp.usable_disclosed_count == 1 or p25_v == p75_v:
        marker_rows = [marker_rows[1]]

    band_data = alt.Data(values=band_row)
    pts_data = alt.Data(values=marker_rows)

    x_scale = alt.Scale(domain=[low_pad, high_pad], nice=False)
    axis_title = f"Annual salary ({cur or 'local currency'})"

    whisker = (
        alt.Chart(band_data)
        .mark_rule(color="#3F3F46", strokeWidth=2)
        .encode(
            x=alt.X(
                "Min:Q",
                scale=x_scale,
                axis=alt.Axis(
                    title=axis_title,
                    format=",.0f",
                    tickCount=5,
                    gridColor=_GRID_DARK,
                    labelColor=_AXIS_TEXT,
                    titleColor=_AXIS_TEXT,
                ),
            ),
            x2="Max:Q",
            y=alt.Y("Series:N", axis=alt.Axis(title=None, labels=False, ticks=False)),
            tooltip=[
                alt.Tooltip("Sample:N", title="Usable sample"),
                alt.Tooltip("MinLabel:N", title="Observed min"),
                alt.Tooltip("P25Label:N", title="P25"),
                alt.Tooltip("MedianLabel:N", title="Median"),
                alt.Tooltip("P75Label:N", title="P75"),
                alt.Tooltip("MaxLabel:N", title="Observed max"),
            ],
        )
    )
    iqr = (
        alt.Chart(band_data)
        .mark_bar(color=_MID_TEAL, opacity=0.72, stroke=_ACCENT_TEAL, strokeWidth=1, height=26, cornerRadius=4)
        .encode(
            x=alt.X("P25:Q", scale=x_scale),
            x2="P75:Q",
            y=alt.Y("Series:N"),
            tooltip=[
                alt.Tooltip("Sample:N", title="Usable sample"),
                alt.Tooltip("P25Label:N", title="P25"),
                alt.Tooltip("MedianLabel:N", title="Median"),
                alt.Tooltip("P75Label:N", title="P75"),
            ],
        )
    )
    median_tick = (
        alt.Chart(band_data)
        .mark_tick(thickness=3, size=36, color=_BRIGHT_TEAL)
        .encode(
            x=alt.X("Median:Q", scale=x_scale),
            y=alt.Y("Series:N"),
            tooltip=[alt.Tooltip("MedianLabel:N", title="Median annual")],
        )
    )
    points = (
        alt.Chart(pts_data)
        .mark_point(filled=True, size=65, color=_BRIGHT_TEAL)
        .encode(
            x=alt.X("Value:Q", scale=x_scale),
            y=alt.Y("Series:N"),
            tooltip=[alt.Tooltip("Stat:N", title="Metric"), alt.Tooltip("Display:N", title="Annual pay")],
        )
    )
    median_label = (
        alt.Chart(alt.Data(values=[r for r in marker_rows if r["Stat"] == "Median"]))
        .mark_text(fontSize=12, fontWeight="bold", color=_INK_LIGHT, dy=-25)
        .encode(
            x=alt.X("Value:Q", scale=x_scale),
            y=alt.Y("Series:N"),
            text=alt.Text("Display:N"),
        )
    )
    layers: list[alt.Chart] = [whisker, iqr, median_tick, points, median_label]
    p25_rows = [r for r in marker_rows if r["Stat"] == "P25"]
    p75_rows = [r for r in marker_rows if r["Stat"] == "P75"]
    if p25_rows:
        layers.append(
            alt.Chart(alt.Data(values=p25_rows))
            .mark_text(fontSize=11, color=_LABEL_LIGHT, dy=26, align="right", dx=-3)
            .encode(
                x=alt.X("Value:Q", scale=x_scale),
                y=alt.Y("Series:N"),
                text=alt.Text("Display:N"),
            )
        )
    if p75_rows:
        layers.append(
            alt.Chart(alt.Data(values=p75_rows))
            .mark_text(fontSize=11, color=_LABEL_LIGHT, dy=26, align="left", dx=3)
            .encode(
                x=alt.X("Value:Q", scale=x_scale),
                y=alt.Y("Series:N"),
                text=alt.Text("Display:N"),
            )
        )
    return _apply_dark_theme(alt.layer(*layers).properties(height=145))


def _disclosure_buckets(comp: CompensationMetrics) -> list[dict[str, Any]]:
    total = comp.total_relevant_postings
    if total <= 0:
        return []
    disclosed_excluded = max(0, comp.disclosed_count - comp.usable_disclosed_count)
    other_excluded = comp.unknown_provenance_count + disclosed_excluded
    raw_buckets = [
        ("Disclosed (usable)", comp.usable_disclosed_count, _ACCENT_TEAL),
        ("Predicted (excluded)", comp.predicted_count, _AMBER),
        ("Missing", comp.missing_salary_count, _SLATE),
        ("Unknown or excluded", other_excluded, _MUTED_GRAY),
    ]
    rows: list[dict[str, Any]] = []
    for label, count, color in raw_buckets:
        if count > 0:
            pct = round((count / total) * 100.0, 1)
            rows.append(
                {
                    "Category": label,
                    "Count": count,
                    "Percent": pct,
                    "Color": color,
                    "Share": f"{count}/{total} ({pct:.1f}%)",
                    "PctText": f"{pct:.0f}%" if pct >= 8.0 else "",
                    "Series": "Coverage",
                }
            )
    return rows


def build_disclosure_bar_chart(comp: CompensationMetrics) -> alt.Chart | None:
    """Horizontal proportional stacked bar showing salary evidence coverage."""
    rows = _disclosure_buckets(comp)
    if not rows:
        return None

    cursor = 0.0
    for row in rows:
        row["Start"] = round(cursor, 2)
        cursor += float(row["Percent"])
        row["End"] = round(min(100.0, cursor), 2)
        row["Mid"] = round((row["Start"] + row["End"]) / 2.0, 2)
    rows[-1]["End"] = 100.0
    rows[-1]["Mid"] = round((rows[-1]["Start"] + 100.0) / 2.0, 2)

    domain = [r["Category"] for r in rows]
    palette = [r["Color"] for r in rows]
    data = alt.Data(values=rows)

    bars = (
        alt.Chart(data)
        .mark_bar(height=22, cornerRadius=3, stroke="#121213", strokeWidth=1.5)
        .encode(
            x=alt.X("Start:Q", scale=alt.Scale(domain=[0, 100]), axis=None),
            x2="End:Q",
            y=alt.Y("Series:N", axis=None),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(domain=domain, range=palette),
                legend=alt.Legend(title=None, orient="bottom", columns=2, labelLimit=200),
            ),
            tooltip=[
                alt.Tooltip("Category:N", title="Status"),
                alt.Tooltip("Share:N", title="Coverage"),
            ],
        )
    )
    labels = (
        alt.Chart(data)
        .mark_text(fontSize=11, fontWeight="bold", color="#FFFFFF")
        .encode(
            x=alt.X("Mid:Q", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Series:N"),
            text=alt.Text("PctText:N"),
        )
    )
    return _apply_dark_theme((bars + labels).properties(height=74))


def build_disclosure_donut_chart(comp: CompensationMetrics) -> alt.Chart | None:
    """Donut chart summarizing disclosed, predicted, missing, and other salary coverage."""
    rows = _disclosure_buckets(comp)
    if not rows:
        return None

    domain = [r["Category"] for r in rows]
    palette = [r["Color"] for r in rows]

    return _apply_dark_theme(
        alt.Chart(alt.Data(values=rows))
        .mark_arc(innerRadius=48, outerRadius=78, stroke="#121213", strokeWidth=2)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "Category:N",
                scale=alt.Scale(domain=domain, range=palette),
                legend=alt.Legend(title=None, orient="bottom", columns=2, labelLimit=180),
            ),
            tooltip=[
                alt.Tooltip("Category:N", title="Status"),
                alt.Tooltip("Share:N", title="Coverage"),
            ],
        )
        .properties(height=210)
    )


def build_employers_bar_chart(demand: DemandMetrics, *, limit: int = 8) -> alt.Chart | None:
    """Horizontal bar chart of top hiring employers."""
    if not demand.top_employers:
        return None

    rows = [
        {
            "Employer": emp.employer,
            "Postings": emp.posting_count,
        }
        for emp in demand.top_employers[:limit]
    ]
    max_cnt = max(r["Postings"] for r in rows)
    emp_order = [r["Employer"] for r in rows]
    data = alt.Data(values=rows)
    bars = (
        alt.Chart(data)
        .mark_bar(color=_COBALT_BLUE, cornerRadiusEnd=4, height=16)
        .encode(
            y=alt.Y(
                "Employer:N",
                sort=emp_order,
                axis=alt.Axis(
                    title=None,
                    labelLimit=200,
                    labelFontSize=12,
                    labelColor=_LABEL_LIGHT,
                ),
            ),
            x=alt.X(
                "Postings:Q",
                scale=alt.Scale(domain=[0, max(3, int(max_cnt * 1.25))]),
                axis=alt.Axis(
                    title="Postings",
                    tickMinStep=1,
                    format="d",
                    gridColor=_GRID_DARK,
                    labelColor=_AXIS_TEXT,
                    titleColor=_AXIS_TEXT,
                ),
            ),
            tooltip=[alt.Tooltip("Employer:N"), alt.Tooltip("Postings:Q")],
        )
    )
    labels = (
        alt.Chart(data)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=11, color=_LABEL_LIGHT)
        .encode(
            y=alt.Y("Employer:N", sort=emp_order),
            x=alt.X("Postings:Q"),
            text=alt.Text("Postings:Q", format="d"),
        )
    )
    height = max(130, len(rows) * 28 + 34)
    return _apply_dark_theme((bars + labels).properties(height=height))


def build_recency_bar_chart(demand: DemandMetrics) -> alt.Chart | None:
    """Vertical cobalt bar chart of posting recency buckets when valid dates exist."""
    if demand.valid_date_count <= 0:
        return None

    order = ["<= 7 days", "8-30 days", "> 30 days"]
    counts = [
        demand.recency_last_7_days,
        demand.recency_8_to_30_days,
        demand.recency_over_30_days,
    ]
    rows = [
        {
            "Window": label,
            "Postings": cnt,
            "Pct": round((cnt / demand.valid_date_count) * 100.0, 1),
        }
        for label, cnt in zip(order, counts)
    ]
    max_cnt = max(counts) or 1
    data = alt.Data(values=rows)
    bars = (
        alt.Chart(data)
        .mark_bar(color=_COBALT_BLUE, cornerRadiusTopLeft=5, cornerRadiusTopRight=5, width=44)
        .encode(
            x=alt.X(
                "Window:N",
                sort=order,
                axis=alt.Axis(title=None, labelAngle=0, labelColor=_LABEL_LIGHT, labelFontSize=12),
            ),
            y=alt.Y(
                "Postings:Q",
                scale=alt.Scale(domain=[0, max(3, int(max_cnt * 1.25))]),
                axis=alt.Axis(
                    title="Valid dated postings",
                    tickMinStep=1,
                    format="d",
                    gridColor=_GRID_DARK,
                    labelColor=_AXIS_TEXT,
                    titleColor=_AXIS_TEXT,
                ),
            ),
            tooltip=[
                alt.Tooltip("Window:N", title="Age bucket"),
                alt.Tooltip("Postings:Q", title="Postings"),
                alt.Tooltip("Pct:Q", title="% of valid dates", format=".1f"),
            ],
        )
    )
    labels = (
        alt.Chart(data)
        .mark_text(dy=-10, fontSize=11, color=_LABEL_LIGHT)
        .encode(
            x=alt.X("Window:N", sort=order),
            y=alt.Y("Postings:Q"),
            text=alt.Text("Postings:Q", format="d"),
        )
    )
    return _apply_dark_theme((bars + labels).properties(height=195))
