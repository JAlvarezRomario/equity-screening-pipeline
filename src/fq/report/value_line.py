"""The value line (user's design, Nov 29, 2026): an axis starting at 0 US dollars a share with the two passes' values
joined by a band (their spread), two vertical lines without numbers (the price at 0% and at 30% margin of safety) and a
dot for today's price; and the company page's value card. Numbers only reach the markup through `float` formatting, so
the SVG is safe to mark as such."""

import json

import pandas as pd
from markupsafe import Markup

from fq.intrinsic import MARK_MAX, MARKS, WIDE_SPREAD

BUFFER_MOS = 30.0  # %, the second vertical line
MARK_NAMES = {"earnings_stability": "Earnings stability", "moat_durability": "Moat durability",
              "balance_sheet": "Balance sheet", "country_governance": "Country and governance",
              "disruption": "Disruption"}  # fmt: skip
MARK_WORDS = ("low risk", "some risk", "high risk")


def _n(v) -> float | None:
    out = pd.to_numeric(v, errors="coerce")
    return float(out) if pd.notna(out) else None


def svg(price, one, two, width: int = 220, height: int = 30, labels: bool = False,
        spread=None, growth=None) -> Markup:
    """The line, empty when a value is missing or not above zero."""
    price, one, two = _n(price), _n(one), _n(two)
    if one is None or two is None or min(one, two) <= 0:
        return Markup("")
    low, high = min(one, two), max(one, two)
    buffer = low * (1 - BUFFER_MOS / 100)
    end = 1.1 * max(high, price or 0.0)
    pad, top = 6, 14 if labels else 4
    y, bottom = top + (height - 8) / 2, top + height - 8
    x = lambda v: pad + v / end * (width - 2 * pad)  # noqa: E731
    total = bottom + (16 if labels else 4)
    sp, gr = _n(spread), _n(growth)
    extra = []
    if sp is not None:
        extra.append(f"spread {sp:.0f}%")
    if gr is not None:
        extra.append(f"terminal growth {gr:.1f}%")
    detail = f" ({', '.join(extra)})" if extra else ""
    said = (f"From 0 US dollars a share. Two estimates: ${low:,.2f} and ${high:,.2f}{detail}. Vertical lines at the "
            f"price with 0% and with 30% margin of safety." + (f" Today's price ${price:,.2f}." if price else ""))  # fmt: skip
    parts = [
        f'<svg class="vline" viewBox="0 0 {width} {total:.0f}" width="{width}" height="{total:.0f}" role="img" '
        f'aria-label="{said}">',
        f"<title>{said}</title>",
        f'<line class="vl-axis" x1="{pad}" y1="{y:.1f}" x2="{width - pad}" y2="{y:.1f}"/>',
        f'<line class="vl-zero" x1="{pad}" y1="{y - 4:.1f}" x2="{pad}" y2="{y + 4:.1f}"/>',
        f'<rect class="vl-band" x="{x(low):.1f}" y="{y - 3:.1f}" width="{max(x(high) - x(low), 0.5):.1f}" height="6"/>',
        f'<line class="vl-mos0" x1="{x(low):.1f}" y1="{top}" x2="{x(low):.1f}" y2="{bottom:.1f}"/>',
        f'<line class="vl-mos30" x1="{x(buffer):.1f}" y1="{top}" x2="{x(buffer):.1f}" y2="{bottom:.1f}"/>',
        *(f'<rect class="vl-value" x="{x(v) - 1.5:.1f}" y="{y - 5:.1f}" width="3" height="10"/>' for v in (low, high)),
    ]
    if price:
        parts.append(f'<circle class="vl-price" cx="{x(price):.1f}" cy="{y:.1f}" r="4"/>')
    if labels:  # the zero and the two estimates; never a number on a vertical line
        parts.append(f'<text class="vl-text" x="{pad}" y="{total - 2:.0f}">0</text>')
    return Markup("".join([*parts, "</svg>"]))


def card(row: pd.Series) -> dict | None:
    """The company page's value card, for a company a list shows or that is held; None without two values."""
    one, two, low = _n(row.get("IV_1")), _n(row.get("IV_2")), _n(row.get("IV"))
    if row.get("Grade_Listed") != True or not low or low <= 0 or one is None or two is None:  # noqa: E712
        return None
    first = one <= two
    try:
        data = json.loads(row.get("IV_Data_1" if first else "IV_Data_2") or "{}")
    except (TypeError, json.JSONDecodeError):
        data = {}
    marks = []
    for key in MARKS:
        v = _n((data.get("marks") or {}).get(key))
        word = MARK_WORDS[int(min(max(v, 0), MARK_MAX))] if v is not None else ""
        marks.append({"name": MARK_NAMES[key], "word": word, "reason": str((data.get("reasons") or {}).get(key) or "")})
    base = (data.get("cases") or {}).get("base") or {}
    get = lambda k: _n(base.get(k))  # noqa: E731
    facts = [
        (label, f"{v:,.0f}" if unit == "$" else f"{v:.1f}%")
        for label, key, unit in (
            ("Normal owner earnings, $m", "owner_earnings", "$"),
            ("Growth, years 1-5", "growth_1_5", "%"),
            ("Growth, years 6-10", "growth_6_10", "%"),
            ("Growth after", "growth_terminal", "%"),
            ("Return on new capital, years 1-5", "roic_1_5", "%"),
            ("Return on new capital, years 6-10", "roic_6_10", "%"),
            ("Surplus assets less claims, $m", "surplus_net", "$"),
        )
        if (v := get(key)) is not None
    ]
    mos, rate, spread = _n(row.get("MoS")), _n(row.get("IV_Rate")), _n(row.get("IV_Spread"))
    lo, hi = _n(row.get("IV_Low")), _n(row.get("IV_High"))
    trap = row.get("IV_Trap")
    pre_checklist = pd.isna(trap) or not str(trap or "").strip()
    return {
        "svg": svg(row.get("currentPrice"), one, two, width=520, height=40, labels=True,
                   spread=spread, growth=row.get("IV_Growth")),
        "one": f"${one:,.2f}", "two": f"${two:,.2f}", "low": f"${low:,.2f}",
        "mos": f"{mos:.0f}%" if mos is not None else "N/A", "rate": f"{rate:.1f}%" if rate is not None else "N/A",
        "spread": f"{spread:.0f}%" if spread is not None else "N/A", "wide": spread is not None and spread > WIDE_SPREAD,
        "range": f"${lo:,.2f} to ${hi:,.2f}" if lo is not None and hi is not None else None,
        "marks": marks, "facts": facts, "for_": str(data.get("case_for") or ""),
        "breaks": [str(b) for b in data.get("breaks") or [] if b], "date": row.get("IV_Date") or "N/A",
        "confidence": data.get("confidence") if data.get("confidence") in ("low", "medium", "high") else None,
        "pre_checklist": pre_checklist,
    }  # fmt: skip
