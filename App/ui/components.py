# ruff: noqa: E501  (HTML templates read better unwrapped)
"""HTML building blocks. Every dynamic string goes through `esc` before it reaches markup."""

from __future__ import annotations

from html import escape

import streamlit as st


def esc(value) -> str:
    return escape(str(value), quote=True)


def render(markup: str) -> None:
    st.html(markup)


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def compact(n: float) -> str:
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e4:
        return f"{n / 1e3:.0f}K"
    return f"{n:,.0f}"


def hero(title: str, subtitle: str, eyebrow: str) -> str:
    words = "".join(
        f'<span class="w"><span style="--i:{i}">{esc(w)}</span></span> '
        for i, w in enumerate(title.split())
    )
    return f"""
    <div class="npi-hero">
      <div class="npi-eyebrow"><span class="npi-dot"></span>{esc(eyebrow)}</div>
      <h1 class="npi-title">{words}</h1>
      <div class="npi-sub"><span class="npi-typed" style="--n:{len(subtitle)}">{esc(subtitle)}</span><span class="npi-caret"></span></div>
      <div class="npi-rule"></div>
    </div>"""


def stat_strip(items: list[tuple[str, str | int]]) -> str:
    """(label, value) pairs; integer values count up from zero."""
    cells = []
    for i, (label, value) in enumerate(items):
        number = (
            f'<b class="npi-count" style="--to:{value}"></b>'
            if isinstance(value, int) else f"<b>{esc(value)}</b>"
        )
        cells.append(f'<div class="npi-stat" style="--i:{i}">{number}<span>{esc(label)}</span></div>')
    return f'<div class="npi-stats">{"".join(cells)}</div>'


def ticker(items: list[tuple[int, str]]) -> str:
    row = "".join(
        f'<span class="npi-ticker-item"><b>{esc(code)}</b>{esc(title.upper())}</span>'
        for code, title in items
    )
    # Two copies side by side so the -50% marquee loops without a seam.
    return f'<div class="npi-ticker" aria-hidden="true"><div class="npi-ticker-track">{row}{row}</div></div>'


def section(eyebrow: str, title: str, text: str = "") -> str:
    body = f"<p>{esc(text)}</p>" if text else ""
    return (f'<div class="npi-section"><div class="npi-eyebrow">{esc(eyebrow)}</div>'
            f"<h2>{esc(title)}</h2>{body}</div>")


def step(label: str) -> str:
    return f'<div class="npi-step">{esc(label)}</div>'


def tag(text: str, kind: str = "") -> str:
    return f'<span class="npi-tag {esc(kind)}">{esc(text)}</span>'


def empty_state(title: str, text: str) -> str:
    return f"""
    <div class="npi-card npi-empty">
      <div class="npi-eyebrow"><span class="npi-dot"></span>Awaiting input</div>
      <h3>{esc(title)}</h3><p>{esc(text)}</p>
    </div>"""


def notice(title: str, text: str, command: str) -> str:
    return f"""
    <div class="npi-card npi-empty">
      {tag("Not connected", "ghost")}
      <h3>{esc(title)}</h3><p>{esc(text)}</p>
      <p class="npi-raw" style="margin-top:1rem">$ {esc(command)}</p>
    </div>"""


def result_card(
    *, run_id: int, stale: bool, eyebrow: str, code: int, title: str,
    dataset_label: str | None, score: float, candidates: list[tuple[int, str, float]],
    facts: list[tuple[str, str]], chips: list[tuple[str, str, bool]], active: int, total: int,
) -> str:
    rows = "".join(
        f"""<div class="npi-row{' top' if i == 0 else ''}" style="--i:{i}" title="Code {c}: {pct(s)}">
              <span class="c">{c}</span><span class="t">{esc(t)}</span><span class="v">{pct(s)}</span>
              <div class="bar"><i style="--w:{max(s * 100, 0.6):.2f}%"></i></div>
            </div>"""
        for i, (c, t, s) in enumerate(candidates)
    )
    fact_html = "".join(f'<div class="npi-fact"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for k, v in facts)
    chip_html = "".join(
        f'<span class="npi-chip{" flag" if flag else ""}" style="--i:{i}"><i>{esc(k)}</i>{esc(v)}</span>'
        for i, (k, v, flag) in enumerate(chips)
    )
    raw = f'<p class="npi-raw">Dataset label · {esc(dataset_label)}</p>' if dataset_label else ""
    stale_bar = (
        '<div class="npi-stale-bar"><span class="npi-dot"></span>'
        "Inputs changed · press Predict to update</div>" if stale else ""
    )
    reliability = (
        f'<div class="npi-subhead">How this model did on code {code} (test set)</div>'
        f'<div class="npi-facts">{fact_html}</div>' if facts else ""
    )
    return f"""
    <div class="npi-result{' stale' if stale else ''}" data-run="{run_id}">
      <div class="npi-card">
        {stale_bar}
        <div class="npi-result-body">
        <div class="npi-eyebrow">{esc(eyebrow)}</div>
        <div class="npi-result-top">
          <div class="npi-code"><small>CODE</small><span class="npi-code-num">{code}</span></div>
          <div class="npi-result-text"><h3>{esc(title)}</h3>{raw}</div>
        </div>
        <div class="npi-conf"><b>{pct(score)}</b><span>model score for code {code}</span></div>
        <div class="npi-meter"><i style="--w:{max(score * 100, 0.6):.2f}%"></i></div>
        <div class="npi-subhead">Top {len(candidates)} candidates</div>
        <div class="npi-rows">{rows}</div>
        {reliability}
        <div class="npi-subhead">What the model saw · {active} of {total} inputs active</div>
        <div class="npi-chips">{chip_html}</div>
        <p class="npi-note">Scores are the model's normalised outputs over all 99 codes, not calibrated
        probabilities. Outlined chips were grouped into OTHER or UNKNOWN, as in training.</p>
        </div>
      </div>
    </div>"""


def ranked_bars(rows: list[tuple[str, str, float, str]], highlight: int | None, scale: float) -> str:
    """rows: (label, sublabel, value, formatted). One series, one hue; `highlight` gets the ink."""
    bars = "".join(
        f"""<div class="npi-bar{' hi' if i == highlight else ''}" style="--i:{i}" title="{esc(label)} {esc(sub)}: {esc(fmt)}">
              <div class="lbl">{esc(label)} <small>{esc(sub)}</small></div>
              <div class="trk"><i style="--w:{value / scale * 100:.2f}%"></i></div>
              <div class="val">{esc(fmt)}</div>
            </div>"""
        for i, (label, sub, value, fmt) in enumerate(rows)
    )
    return f'<div class="npi-bars">{bars}</div>'


def table(headers: list[str], rows: list[list[str]], bold_col: int | None = None) -> str:
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(
            f"<td>{'<b>' if j == 0 or j == bold_col else ''}{esc(c)}{'</b>' if j == 0 or j == bold_col else ''}</td>"
            for j, c in enumerate(r)
        ) + "</tr>"
        for r in rows
    )
    return f'<div class="npi-table-wrap"><table class="npi-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def details(summary: str, inner: str) -> str:
    return f'<details class="npi-details"><summary>{esc(summary)}</summary>{inner}</details>'


def model_card(*, name: str, family: str, status: str, live: bool, text: str,
               layers: list[tuple[str, float, bool]], spec: list[tuple[str, str]]) -> str:
    arch = "".join(
        f'<div><i class="{"light" if light else ""}" style="--h:{h:.0f}; --i:{i}"></i><span>{esc(lbl)}</span></div>'
        for i, (lbl, h, light) in enumerate(layers)
    )
    dl = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in spec)
    return f"""
    <div class="npi-card hover npi-model">
      <div style="display:flex;justify-content:space-between;gap:.5rem">{tag(family)}{tag(status, "solid" if live else "ghost")}</div>
      <h3>{esc(name)}</h3><p>{esc(text)}</p>
      <div class="npi-arch">{arch}</div>
      <dl class="npi-spec">{dl}</dl>
    </div>"""


def pipeline_card(*, letter: str, name: str, kind: str, text: str,
                  nums: list[tuple[str, str]], delay: int) -> str:
    facts = "".join(f'<div class="npi-fact"><b>{esc(v)}</b><span>{esc(k)}</span></div>' for k, v in nums)
    return f"""
    <div class="npi-card hover npi-pipe" style="animation-delay:{delay}ms">
      <div class="npi-head"><span class="npi-letter">{esc(letter)}</span>{tag(kind)}</div>
      <h3>{esc(name)}</h3><p>{esc(text)}</p>
      <div class="npi-nums">{facts}</div>
    </div>"""


def timeline(steps: list[tuple[str, str, str]]) -> str:
    items = "".join(
        f'<div class="npi-tl" style="--i:{i}"><b>{esc(big)}</b><strong>{esc(head)}</strong><span>{esc(text)}</span></div>'
        for i, (big, head, text) in enumerate(steps)
    )
    return f'<div class="npi-timeline">{items}</div>'


def delta_grid(columns: list[str], rows: list[tuple[str, list[float]]]) -> str:
    """Signed changes in percentage points; the arrow and sign carry direction, not colour."""
    cells = ['<div class="h">Change vs A</div>'] + [f'<div class="h">{esc(c)}</div>' for c in columns]
    for label, values in rows:
        cells.append(f'<div class="r">{esc(label)}</div>')
        for v in values:
            arrow = "▲" if v > 0 else "▼" if v < 0 else "■"
            cells.append(
                f'<div class="n{" down" if v < 0 else ""}">{arrow} {v * 100:+.2f}<small>pp</small></div>'
            )
    return f'<div class="npi-table-wrap"><div class="npi-delta">{"".join(cells)}</div></div>'


def takeaways(items: list[tuple[str, str]]) -> str:
    cards = "".join(
        f'<div class="npi-card" style="animation-delay:{i * 90}ms"><b>{esc(h)}</b><span>{esc(t)}</span></div>'
        for i, (h, t) in enumerate(items)
    )
    return f'<div class="npi-takeaways">{cards}</div>'


def footer(left: str, right: str) -> str:
    return f'<div class="npi-footer"><span>{esc(left)}</span><span>{esc(right)}</span></div>'
