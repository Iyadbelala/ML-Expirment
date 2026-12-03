# ruff: noqa: E501  (the CSS below reads better one rule per line)
"""Black-on-white, type-led theme with motion.

Selectors target Streamlit 1.68's own markup (data-testid + react-aria attributes).
All motion is CSS-only and switches off under `prefers-reduced-motion`.
"""

import streamlit as st

CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
  --ink: #0b0b0b;
  --ink-2: #4a4a4a;
  --ink-3: #737373;
  --muted-mark: #8c8c8c;
  --line: #e6e6e6;
  --track: #f0f0f0;
  --wash: #f7f7f7;
  --paper: #ffffff;
  --sans: 'Inter', 'Helvetica Neue', Helvetica, Arial, sans-serif;
  --mono: 'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, monospace;
  --ease: cubic-bezier(.2, .7, .1, 1);
}

@property --npi-num { syntax: '<integer>'; initial-value: 0; inherits: false; }

/* ---------- Page chrome ---------- */
.stApp { background: var(--paper); color: var(--ink); }
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp td, .stApp th,
.stApp span[data-type] { font-family: var(--sans); }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stDecoration"], [data-testid="stAppDeployButton"] { display: none; }
[data-testid="stMainBlockContainer"] { max-width: 1180px; padding: 2.4rem 2.2rem 5rem; }
.stApp ::selection { background: var(--ink); color: var(--paper); }

/* ---------- Hero ---------- */
.npi-hero { position: relative; padding: .4rem 0 1.6rem; }
.npi-eyebrow {
  font: 700 .72rem/1 var(--mono); letter-spacing: .16em; text-transform: uppercase;
  color: var(--ink-2); display: flex; gap: .6rem; align-items: center;
}
.npi-dot { width: .5rem; height: .5rem; border-radius: 50%; background: var(--ink);
  animation: npi-pulse 2.4s ease-in-out infinite; }
.npi-title {
  font-size: clamp(2.8rem, 7vw, 5.6rem); font-weight: 900; line-height: .92;
  letter-spacing: -.055em; margin: 1.1rem 0 1rem; color: var(--ink);
}
.npi-title .w { display: inline-block; overflow: hidden; vertical-align: top; padding-bottom: .06em; }
.npi-title .w > span {
  display: inline-block; transform: translateY(108%);
  animation: npi-rise .95s var(--ease) forwards;
  animation-delay: calc(var(--i) * 110ms + 120ms);
}
.npi-sub { font: 500 1rem/1.4 var(--mono); color: var(--ink-2); display: flex; align-items: center; }
.npi-typed {
  display: inline-block; overflow: hidden; white-space: nowrap; width: 0;
  animation: npi-type 1.5s steps(var(--n)) .9s forwards;
}
.npi-caret { display: inline-block; width: .55ch; height: 1.15em; background: var(--ink);
  margin-left: 2px; animation: npi-blink 1s step-end infinite; }
.npi-rule { height: 3px; background: var(--ink); transform-origin: left;
  transform: scaleX(0); animation: npi-draw 1.1s var(--ease) .35s forwards; margin-top: 1.6rem; }

.npi-stats { display: grid; grid-template-columns: repeat(5, 1fr); border-bottom: 1px solid var(--line); }
.npi-stat { padding: 1.1rem 0 1.15rem; opacity: 0; animation: npi-fade-up .7s var(--ease) forwards;
  animation-delay: calc(var(--i) * 90ms + 700ms); }
.npi-stat + .npi-stat { padding-left: 1.2rem; border-left: 1px solid var(--line); }
.npi-stat b { display: block; font-size: 1.9rem; font-weight: 900; letter-spacing: -.04em; line-height: 1; }
.npi-stat span { font-size: .8rem; font-weight: 600; color: var(--ink-3); }
.npi-count { animation: npi-count 1.8s var(--ease) .8s forwards; counter-reset: npi var(--npi-num); }
.npi-count::after { content: counter(npi); }

.npi-ticker { overflow: hidden; border-bottom: 1px solid var(--line); padding: .7rem 0;
  mask-image: linear-gradient(90deg, transparent, #000 6%, #000 94%, transparent); }
.npi-ticker-track { display: inline-flex; gap: 2.6rem; white-space: nowrap;
  animation: npi-marquee 70s linear infinite; }
.npi-ticker:hover .npi-ticker-track { animation-play-state: paused; }
.npi-ticker-item { font: 600 .78rem/1 var(--mono); letter-spacing: .04em; color: var(--ink-2); }
.npi-ticker-item b { color: var(--ink); margin-right: .55rem; }

/* ---------- Tabs ---------- */
[data-testid="stTabs"] [role="tablist"] { gap: 2.4rem; margin-top: .6rem; }
[data-testid="stTab"] { height: 3.4rem; }
[data-testid="stTab"] p { font-size: 1.02rem; font-weight: 800; letter-spacing: -.015em;
  color: var(--ink-3); transition: color .25s var(--ease); }
[data-testid="stTab"][data-selected] p, [data-testid="stTab"][data-hovered] p { color: var(--ink); }
[data-testid="stTab"] .react-aria-SelectionIndicator { height: 3px; }
[data-testid="stTab"][data-selected] .react-aria-SelectionIndicator { background-color: var(--ink); }
[data-testid="stTabPanel"]:not([data-st-inactive]) > div { animation: npi-fade-up .55s var(--ease) both; }

/* ---------- Section headings ---------- */
.npi-section { margin: 1.4rem 0 .9rem; animation: npi-fade-up .6s var(--ease) both; }
.npi-section .npi-eyebrow { margin-bottom: .55rem; }
.npi-section h2 { font-size: 1.85rem; font-weight: 900; letter-spacing: -.04em; line-height: 1.05;
  margin: 0; padding: 0; color: var(--ink); }
.npi-section p { color: var(--ink-2); font-size: .98rem; margin: .5rem 0 0; max-width: 60ch; }
.npi-step { font: 700 .72rem/1 var(--mono); letter-spacing: .14em; text-transform: uppercase;
  color: var(--ink); margin: 1.5rem 0 .35rem; display: flex; align-items: center; gap: .7rem; }
.npi-step::after { content: ""; flex: 1; height: 1px; background: var(--line); }

/* ---------- Widgets ---------- */
[data-testid="stWidgetLabel"] p { font-weight: 700; font-size: .86rem; color: var(--ink); }
[data-testid="stSelectbox"] [role="group"],
[data-testid="stDateInputField"],
[data-testid="stTimeInputTimeDisplay"] {
  background: var(--paper); border: 1.5px solid var(--line); border-radius: 12px;
  transition: border-color .2s var(--ease), box-shadow .2s var(--ease);
}
[data-testid="stSelectbox"] [role="group"]:hover,
[data-testid="stDateInputField"]:hover,
[data-testid="stTimeInputTimeDisplay"]:hover { border-color: var(--ink); }
[data-testid="stSelectbox"] [role="group"]:focus-within,
[data-testid="stDateInputField"]:focus-within,
[data-testid="stTimeInputTimeDisplay"]:focus-within {
  border-color: var(--ink); box-shadow: 0 0 0 4px rgba(11, 11, 11, .07);
}
[data-testid="stSelectbox"] input { font-weight: 600; color: var(--ink); }

/* Streamlit injects its own styles after ours, so selected states need the extra weight. */
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] {
  min-height: 2.75rem; transition: background-color .2s var(--ease), color .2s var(--ease); }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"] p { font-weight: 700; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"]:hover p { color: var(--ink); }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] {
  background-color: var(--ink) !important; border-color: var(--ink) !important; }
[data-testid="stButtonGroup"] button[data-variant="segmented_control"][aria-checked="true"] p {
  color: var(--paper) !important; }

[data-testid="stButtonGroup"] button[data-variant="pills"] {
  border: 1.5px solid var(--line); background: var(--paper);
  transition: border-color .2s var(--ease), transform .2s var(--ease); }
[data-testid="stButtonGroup"] button[data-variant="pills"] p { font-weight: 600; }
[data-testid="stButtonGroup"] button[data-variant="pills"]:hover {
  border-color: var(--ink); transform: translateY(-1px); }
[data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"] {
  background-color: var(--ink) !important; border-color: var(--ink) !important; }
[data-testid="stButtonGroup"] button[data-variant="pills"][aria-checked="true"] p {
  color: var(--paper) !important; }

button[data-testid="stBaseButton-primary"] {
  min-height: 3.6rem; border-radius: 14px; border: 2px solid var(--ink);
  background: var(--ink); color: var(--paper);
  transition: background .25s var(--ease), color .25s var(--ease), transform .12s var(--ease);
}
button[data-testid="stBaseButton-primary"] p { font-size: 1.02rem; font-weight: 800; letter-spacing: -.01em; }
button[data-testid="stBaseButton-primary"] p::after {
  content: "→"; display: inline-block; margin-left: .55rem; transition: transform .25s var(--ease); }
button[data-testid="stBaseButton-primary"]:hover:not(:disabled) { background: var(--paper); color: var(--ink); }
button[data-testid="stBaseButton-primary"]:hover:not(:disabled) p::after { transform: translateX(6px); }
button[data-testid="stBaseButton-primary"]:active:not(:disabled) { transform: scale(.985); }
button[data-testid="stBaseButton-primary"]:disabled { background: var(--track); border-color: var(--track);
  color: var(--ink-3); }
button[data-testid="stBaseButton-primary"]:disabled p::after { content: none; }

/* ---------- Cards ---------- */
.npi-card { border: 1.5px solid var(--line); border-radius: 18px; padding: 1.5rem 1.6rem;
  background: var(--paper); animation: npi-fade-up .6s var(--ease) both;
  transition: border-color .25s var(--ease), transform .25s var(--ease), box-shadow .25s var(--ease); }
.npi-card.hover:hover { border-color: var(--ink); transform: translateY(-3px);
  box-shadow: 0 14px 30px -18px rgba(0, 0, 0, .35); }
.npi-tag { display: inline-flex; align-items: center; gap: .4rem; font: 700 .68rem/1 var(--mono);
  letter-spacing: .12em; text-transform: uppercase; border: 1.5px solid var(--ink);
  border-radius: 999px; padding: .38rem .6rem; color: var(--ink); }
.npi-tag.solid { background: var(--ink); color: var(--paper); }
.npi-tag.ghost { border-color: var(--line); color: var(--ink-3); }

/* ---------- Result ---------- */
.npi-stale-bar { display: flex; gap: .6rem; align-items: center; background: var(--ink); color: var(--paper);
  font: 700 .7rem/1.3 var(--mono); letter-spacing: .12em; text-transform: uppercase;
  padding: .8rem 1rem; border-radius: 10px; margin-bottom: 1.3rem; animation: npi-fade-up .4s var(--ease) both; }
.npi-stale-bar .npi-dot { background: var(--paper); flex: none; }
.npi-result.stale .npi-result-body { opacity: .3; transition: opacity .3s var(--ease); }
.npi-result-top { display: flex; gap: 1.6rem; align-items: flex-start; margin-top: 1.1rem; }
.npi-code { min-width: 7.2rem; }
.npi-code small { display: block; font: 700 .68rem/1 var(--mono); letter-spacing: .16em; color: var(--ink-3); }
.npi-code-num { display: block; font-size: 6.2rem; font-weight: 900; letter-spacing: -.07em; line-height: .86;
  margin-top: .45rem; animation: npi-slot .8s var(--ease) both; }
.npi-result-text h3 { font-size: 1.55rem; font-weight: 900; letter-spacing: -.035em; line-height: 1.1;
  margin: 1.3rem 0 .45rem; padding: 0; color: var(--ink);
  animation: npi-fade-up .6s var(--ease) .12s both; }
.npi-raw { font: 500 .76rem/1.4 var(--mono); color: var(--ink-3); margin: 0; }
.npi-conf { display: flex; align-items: baseline; gap: .6rem; margin: 1.4rem 0 .55rem; }
.npi-conf b { font-size: 2.3rem; font-weight: 900; letter-spacing: -.05em; line-height: 1; }
.npi-conf span { font-size: .85rem; font-weight: 600; color: var(--ink-2); }
.npi-meter { height: 10px; background: var(--track); border-radius: 999px; overflow: hidden; }
.npi-meter > i { display: block; height: 100%; width: var(--w); background: var(--ink);
  border-radius: 999px; animation: npi-grow 1.1s var(--ease) .2s both; }

.npi-subhead { font: 700 .7rem/1 var(--mono); letter-spacing: .14em; text-transform: uppercase;
  color: var(--ink-3); margin: 1.7rem 0 .8rem; }
.npi-rows { display: grid; gap: .6rem; }
.npi-row { display: grid; grid-template-columns: 2.6rem minmax(0, 1fr) 4.2rem; gap: .2rem .8rem;
  align-items: center; opacity: 0; animation: npi-fade-up .5s var(--ease) forwards;
  animation-delay: calc(var(--i) * 70ms + 250ms); }
.npi-row .c { font: 700 .95rem/1 var(--mono); }
.npi-row .t { font-size: .86rem; font-weight: 600; color: var(--ink); white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }
.npi-row .v { font-size: .9rem; font-weight: 800; text-align: right; font-variant-numeric: tabular-nums; }
.npi-row .bar { grid-column: 2 / 4; height: 6px; background: var(--track); border-radius: 999px; overflow: hidden; }
.npi-row .bar > i { display: block; height: 100%; width: var(--w); background: var(--muted-mark);
  border-radius: 999px; animation: npi-grow .9s var(--ease) both; animation-delay: calc(var(--i) * 70ms + 300ms); }
.npi-row.top .bar > i { background: var(--ink); }
.npi-row.top .t { font-weight: 800; }

.npi-facts { display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; }
.npi-fact { background: var(--wash); border-radius: 12px; padding: .8rem .9rem; }
.npi-fact b { display: block; font-size: 1.25rem; font-weight: 900; letter-spacing: -.03em; }
.npi-fact span { font-size: .74rem; font-weight: 600; color: var(--ink-3); }

.npi-chips { display: flex; flex-wrap: wrap; gap: .45rem; }
.npi-chip { display: inline-flex; gap: .45rem; align-items: baseline; border: 1.5px solid var(--line);
  border-radius: 999px; padding: .38rem .7rem; font-size: .8rem; font-weight: 700;
  opacity: 0; animation: npi-pop .45s var(--ease) forwards; animation-delay: calc(var(--i) * 40ms + 400ms); }
.npi-chip i { font: 500 .68rem/1 var(--mono); font-style: normal; color: var(--ink-3);
  text-transform: uppercase; letter-spacing: .08em; }
.npi-chip.flag { border-color: var(--ink); }
.npi-note { font-size: .78rem; color: var(--ink-3); margin: 1.2rem 0 0; line-height: 1.5; }

.npi-empty { min-height: 26rem; display: flex; flex-direction: column; justify-content: center;
  border-style: dashed; }
.npi-empty > .npi-tag { align-self: flex-start; }
.npi-empty h3 { font-size: 2.1rem; font-weight: 900; letter-spacing: -.045em; line-height: 1.02; margin: .9rem 0 .6rem; }
.npi-empty p { color: var(--ink-2); margin: 0; max-width: 34ch; }

/* ---------- Charts: ranked bars (single series, emphasis on one) ---------- */
.npi-bars { display: grid; gap: .95rem; margin-top: .4rem; }
.npi-bar { display: grid; grid-template-columns: 14.5rem minmax(0, 1fr) 4.6rem; gap: 1rem; align-items: center;
  opacity: 0; animation: npi-fade-up .5s var(--ease) forwards; animation-delay: calc(var(--i) * 60ms); }
.npi-bar .lbl { font-size: .88rem; font-weight: 700; display: flex; gap: .5rem; align-items: baseline;
  white-space: nowrap; }
.npi-bar .lbl small { font: 600 .7rem/1 var(--mono); color: var(--ink-3); }
.npi-bar .trk { height: 22px; position: relative; border-left: 1px solid var(--line); }
.npi-bar .trk > i { position: absolute; left: 0; top: 0; bottom: 0; width: var(--w);
  background: var(--muted-mark); border-radius: 0 4px 4px 0; animation: npi-grow .9s var(--ease) both;
  animation-delay: calc(var(--i) * 60ms + 120ms); transition: filter .2s; }
.npi-bar:hover .trk > i { filter: brightness(.82); }
.npi-bar.hi .trk > i { background: var(--ink); }
.npi-bar.hi .lbl { font-weight: 900; }
.npi-bar .val { font-size: .95rem; font-weight: 800; font-variant-numeric: tabular-nums; text-align: right; }
.npi-caption { font-size: .82rem; color: var(--ink-3); margin: .9rem 0 0; }

/* ---------- Tables ---------- */
.npi-table-wrap { overflow-x: auto; margin-top: .4rem; }
table.npi-table { width: 100%; border-collapse: collapse; font-size: .84rem; }
table.npi-table th { font: 700 .66rem/1.2 var(--mono); letter-spacing: .1em; text-transform: uppercase;
  color: var(--ink-3); text-align: right; padding: .55rem .6rem; border-bottom: 1.5px solid var(--ink); }
table.npi-table th:first-child, table.npi-table td:first-child { text-align: left; white-space: nowrap; }
table.npi-table td { padding: .6rem .6rem; border-bottom: 1px solid var(--line); text-align: right;
  font-variant-numeric: tabular-nums; font-weight: 600; }
table.npi-table tr:hover td { background: var(--wash); }
table.npi-table td b { font-weight: 900; }
details.npi-details { margin-top: 1.1rem; }
details.npi-details summary { cursor: pointer; font: 700 .72rem/1 var(--mono); letter-spacing: .12em;
  text-transform: uppercase; color: var(--ink); list-style: none; display: inline-flex; gap: .5rem; }
details.npi-details summary::before { content: "+"; transition: transform .2s; }
details.npi-details[open] summary::before { transform: rotate(45deg); }

/* ---------- Model & pipeline cards ---------- */
.npi-model h3, .npi-pipe h3 { font-size: 1.6rem; font-weight: 900; letter-spacing: -.04em; line-height: 1.05;
  margin: .9rem 0 .4rem; padding: 0; }
.npi-model p, .npi-pipe p { color: var(--ink-2); font-size: .9rem; line-height: 1.5; margin: 0; }
.npi-spec { display: grid; grid-template-columns: 8.5rem 1fr; gap: .45rem 1rem; margin: 1.1rem 0 0;
  font-size: .84rem; }
.npi-spec dt { font: 600 .7rem/1.6 var(--mono); letter-spacing: .06em; text-transform: uppercase; color: var(--ink-3); }
.npi-spec dd { margin: 0; font-weight: 600; }
.npi-arch { display: flex; align-items: flex-end; gap: .5rem; margin: 1.2rem 0 .2rem; height: 5.2rem; }
.npi-arch div { flex: 1; display: flex; flex-direction: column; justify-content: flex-end;
  align-items: center; gap: .35rem; height: 100%; }
.npi-arch i { display: block; width: 100%; height: max(6px, calc(var(--h) * .62px)); background: var(--ink);
  border-radius: 6px 6px 0 0;
  transform-origin: bottom; animation: npi-grow-y .8s var(--ease) both; animation-delay: calc(var(--i) * 90ms + 200ms); }
.npi-arch i.light { background: var(--muted-mark); }
.npi-arch span { font: 700 .66rem/1 var(--mono); color: var(--ink-2); }

.npi-letter { font-size: 4.6rem; font-weight: 900; letter-spacing: -.07em; line-height: .8; }
.npi-pipe .npi-head { display: flex; justify-content: space-between; align-items: flex-start; }
.npi-nums { display: grid; grid-template-columns: 1fr 1fr; gap: .6rem; margin-top: 1.1rem; }

.npi-timeline { position: relative; display: grid; grid-template-columns: repeat(6, 1fr); gap: 0; margin: .6rem 0 .4rem; }
.npi-timeline::before { content: ""; position: absolute; top: .55rem; left: 0; right: 0; height: 2px;
  background: var(--ink); transform-origin: left; animation: npi-draw 1.4s var(--ease) .2s both; }
.npi-tl { position: relative; padding: 1.7rem .9rem 0 0; opacity: 0; animation: npi-fade-up .6s var(--ease) forwards;
  animation-delay: calc(var(--i) * 140ms + 300ms); }
.npi-tl::before { content: ""; position: absolute; top: .2rem; left: 0; width: .8rem; height: .8rem;
  border-radius: 50%; background: var(--paper); border: 2px solid var(--ink); }
.npi-tl b { display: block; font-size: 1.35rem; font-weight: 900; letter-spacing: -.04em; line-height: 1.05; }
.npi-tl strong { display: block; font-size: .86rem; font-weight: 800; margin: .5rem 0 .25rem; }
.npi-tl span { display: block; font-size: .78rem; color: var(--ink-2); line-height: 1.45; }

.npi-delta { display: grid; grid-template-columns: 9rem repeat(4, 1fr); border-top: 1.5px solid var(--ink); }
.npi-delta > div { padding: .85rem .6rem; border-bottom: 1px solid var(--line); font-size: .9rem; }
.npi-delta .h { font: 700 .66rem/1.3 var(--mono); letter-spacing: .1em; text-transform: uppercase; color: var(--ink-3); }
.npi-delta .r { font-weight: 800; }
.npi-delta .n { font-weight: 800; font-variant-numeric: tabular-nums; }
.npi-delta .n.down { color: var(--ink-3); }
.npi-delta .n small { font-weight: 600; color: var(--ink-3); margin-left: .25rem; }

.npi-takeaways { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; }
.npi-takeaways .npi-card b { display: block; font-size: 1.05rem; font-weight: 900; letter-spacing: -.02em; margin-bottom: .45rem; }
.npi-takeaways .npi-card span { font-size: .86rem; color: var(--ink-2); line-height: 1.5; }

.npi-footer { margin-top: 3.4rem; padding-top: 1.2rem; border-top: 1px solid var(--line);
  display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
  font: 600 .72rem/1.5 var(--mono); letter-spacing: .04em; color: var(--ink-3); }

/* ---------- Motion ---------- */
@keyframes npi-rise { to { transform: translateY(0); } }
@keyframes npi-type { to { width: calc(var(--n) * 1ch); } }
@keyframes npi-blink { 50% { opacity: 0; } }
@keyframes npi-draw { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes npi-fade-up { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes npi-pop { from { opacity: 0; transform: scale(.85); } to { opacity: 1; transform: none; } }
@keyframes npi-grow { from { width: 0; } to { width: var(--w); } }
@keyframes npi-grow-y { from { transform: scaleY(0); } to { transform: scaleY(1); } }
@keyframes npi-slot { from { opacity: 0; transform: translateY(45%); filter: blur(6px); }
  to { opacity: 1; transform: none; filter: none; } }
@keyframes npi-pulse { 0%, 100% { transform: scale(1); opacity: 1; } 50% { transform: scale(.55); opacity: .35; } }
@keyframes npi-count { from { --npi-num: 0; } to { --npi-num: var(--to); } }
@keyframes npi-marquee { from { transform: translateX(0); } to { transform: translateX(-50%); } }

@media (prefers-reduced-motion: reduce) {
  .stApp *, .stApp *::before, .stApp *::after {
    animation-duration: 1ms !important; animation-delay: 0ms !important;
    animation-iteration-count: 1 !important; transition-duration: 1ms !important;
  }
  .npi-ticker-track { animation: none !important; }
}

/* ---------- Narrow screens ---------- */
@media (max-width: 900px) {
  .npi-stats { grid-template-columns: repeat(3, 1fr); }
  .npi-stat:nth-child(4) { padding-left: 0; border-left: 0; }
  .npi-timeline { grid-template-columns: repeat(2, 1fr); row-gap: 1.6rem; }
  .npi-timeline::before { display: none; }
  .npi-takeaways { grid-template-columns: 1fr; }
  .npi-facts { grid-template-columns: repeat(2, 1fr); }
  .npi-bar { grid-template-columns: 5.5rem minmax(0, 1fr) 4rem; }
  .npi-bar .lbl small { display: none; }
  .npi-delta { grid-template-columns: 5.5rem repeat(4, 1fr); min-width: 27rem; }
  .npi-delta > div { padding: .7rem .4rem; font-size: .78rem; }
  .npi-typed { width: auto; white-space: normal; animation: none; }
  .npi-caret { display: none; }
  [data-testid="stButtonGroup"] [role="radiogroup"] { flex-wrap: wrap; }
  .npi-code-num { font-size: 4.6rem; }
  .npi-result-top { gap: 1rem; }
}
"""


def inject() -> None:
    # st.html sanitises a leading <style> element away; markdown keeps raw style blocks.
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
