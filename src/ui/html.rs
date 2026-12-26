//! One unified kit for standalone offline HTML pages.
//!
//! Every report page (`eval`, `compare`, `climb`, `doctor`, `training`, `defer`, `serve`) shares
//! this single stylesheet ([`STYLE`]), single HTML/SVG escaping function ([`escape`]), strict
//! Content Security Policy ([`CSP_STATIC`] / [`csp_for_script`]), number formatters, dictionary
//! page frame ([`Page`]), dot/interval track tables, and inline SVG charts.
//!
//! All text from datasets, models, files, and remote servers is treated as untrusted and passes
//! through [`escape`]. Static report pages emit zero JavaScript and zero external URLs.

use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use super::{clean, clock};

/// Typographic dash used when a number is missing or not finite.
pub const DASH: &str = "–";

/// Strict Content Security Policy for zero-script standalone report pages.
pub const CSP_STATIC: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'";

/// Single unified stylesheet for every lemmata HTML page (light, dark, mobile, tablet, print).
pub const STYLE: &str = r##"
:root {
  color-scheme: light dark;
  --page: #ffffff;
  --ink: #191919;
  --muted: #666666;
  --base: #8a8a8a;
  --new: #257de0;
  --link: #1b64be;
  --good: #0a7d1f;
  --bad: #c42b2c;
  --warn: #8a5a00;
  --rule: #e6e6e6;
  --axis: #c2c2c2;
  --target-bg: color-mix(in srgb, var(--new) 12%, transparent);
}
@media (prefers-color-scheme: dark) {
  :root {
    --page: #191919;
    --ink: #efefef;
    --muted: #9c9c9c;
    --base: #8f8f8f;
    --new: #338ced;
    --link: #6aabf1;
    --good: #3cc457;
    --bad: #f07373;
    --warn: #fbb315;
    --rule: #2e2e2e;
    --axis: #4a4a4a;
    --target-bg: color-mix(in srgb, var(--new) 18%, transparent);
  }
}
*, *::before, *::after { box-sizing: border-box; }
html { background: var(--page); color: var(--ink); }
body {
  margin: 0 auto;
  max-width: 1120px;
  padding: 36px 24px 56px;
  background: var(--page);
  color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  -webkit-font-smoothing: antialiased;
}
body.compact { padding: 28px 24px 36px; line-height: 1.48; }
header { margin-bottom: 24px; }
body.compact header { margin-bottom: 16px; }
.meta {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 4px 24px;
  font-size: 13px;
  color: var(--muted);
}
.meta > span { min-width: 0; overflow-wrap: anywhere; }
.meta .model-name { color: var(--ink); font-weight: 500; overflow-wrap: anywhere; }
h1 {
  margin: 8px 0 0;
  font-size: 30px;
  font-weight: 500;
  line-height: 1.24;
  letter-spacing: -0.02em;
  max-width: 72ch;
  overflow-wrap: anywhere;
}
.lead-note, .lead-meta {
  margin: 10px 0 0;
  font-size: 13px;
  color: var(--muted);
  max-width: 72ch;
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.hint-line, .warn-line {
  margin: 10px 0 0;
  font-size: 13px;
  color: var(--warn);
  max-width: 72ch;
  overflow-wrap: anywhere;
}
h2 {
  margin: 0 0 10px;
  font-size: 20px;
  font-weight: 600;
  line-height: 1.3;
  letter-spacing: -0.01em;
  overflow-wrap: anywhere;
}
h3 {
  margin: 16px 0 6px;
  font-size: 15px;
  font-weight: 600;
  line-height: 1.35;
  overflow-wrap: anywhere;
}
.matrix-wrap h3, .multiples-3 h3, .q-block h3, .seed-box h3,
.charts-2 > div > h3, .details-body h3:first-child { margin-top: 0; }
p { margin: 0 0 10px; max-width: 72ch; overflow-wrap: anywhere; }
.note { font-size: 13px; color: var(--muted); line-height: 1.45; }
.nu { white-space: nowrap; }
.good { color: var(--good); }
.bad { color: var(--bad); }
.warn { color: var(--warn); }
a { color: var(--link); text-underline-offset: 2px; }
a:hover { text-decoration-thickness: 2px; }
:where(a, summary, button, input, textarea, [tabindex="0"]):focus-visible {
  outline: 2px solid var(--link);
  outline-offset: 3px;
  border-radius: 2px;
}
.sr-only {
  position: absolute;
  clip-path: inset(50%);
  width: 1px;
  height: 1px;
  overflow: hidden;
  white-space: nowrap;
}
main > section { margin-top: 36px; }
body.compact main > section { margin-top: 24px; }
main > section:first-child { margin-top: 0; }
.scroll { overflow-x: auto; max-width: 100%; }
table {
  width: 100%;
  border-collapse: collapse;
  font-variant-numeric: tabular-nums;
}
th, td {
  padding: 8px 16px 8px 0;
  text-align: left;
  border-bottom: 1px solid var(--rule);
  vertical-align: middle;
}
body.compact th, body.compact td { padding: 5px 16px 5px 0; }
th:last-child, td:last-child,
body.compact th:last-child, body.compact td:last-child { padding-right: 0; }
th {
  font-size: 13px;
  font-weight: 500;
  color: var(--muted);
  white-space: nowrap;
}
tbody th[scope="row"] {
  white-space: normal;
  overflow-wrap: break-word;
  color: var(--ink);
  font-size: 15px;
  font-weight: 500;
}
table.track-table tbody th[scope="row"] { overflow-wrap: anywhere; }
th.num, td.num { text-align: right; white-space: nowrap; }
td.status-col { white-space: nowrap; font-size: 13px; font-weight: 600; }
tr.summary-row th, tr.summary-row td,
tr.best-row th, tr.best-row td,
tr.chosen-row th, tr.chosen-row td { font-weight: 600; }
.sub-desc {
  display: block;
  font-size: 13px;
  font-weight: 400;
  color: var(--muted);
  white-space: normal;
  overflow-wrap: anywhere;
}
.track-col { width: 320px; min-width: 210px; padding-left: 8px; padding-right: 16px; }
.track-col-compact { width: 240px; min-width: 220px; padding-left: 8px; padding-right: 12px; }
.track-col-compact .scale-head .mid-tick { display: none; }
.scale-head, .track-axis-mobile {
  position: relative;
  height: 16px;
  font-size: 11px;
  font-weight: 500;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  line-height: 16px;
}
.scale-head > span, .track-axis-mobile > span {
  position: absolute;
  top: 0;
  white-space: nowrap;
}
.scale-head > span:nth-child(1), .track-axis-mobile > span:nth-child(1) { left: 2.5%; }
.scale-head > span:nth-child(2), .track-axis-mobile > span:nth-child(2) { left: 26.25%; transform: translateX(-50%); }
.scale-head > span:nth-child(3), .track-axis-mobile > span:nth-child(3) { left: 50%; transform: translateX(-50%); }
.scale-head > span:nth-child(4), .track-axis-mobile > span:nth-child(4) { left: 73.75%; transform: translateX(-50%); }
.scale-head > span:nth-child(5), .track-axis-mobile > span:nth-child(5) { right: 2.5%; }
.track-col:not(.track-col-compact) .scale-head > span:nth-child(1) { left: 2.5%; transform: translateX(-50%); }
.track-col:not(.track-col-compact) .scale-head > span:nth-child(5) { left: 97.5%; right: auto; transform: translateX(-50%); }
.track-axis-mobile {
  display: none;
  height: 22px;
  padding: 2px 0 4px;
  border-bottom: 1px solid var(--rule);
}
.track-axis-mobile > span { top: 2px; }
.track-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 18px;
  font-size: 13px;
  color: var(--muted);
  margin-bottom: 8px;
  max-width: 100%;
}
.leg-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  max-width: 100%;
  min-width: 0;
  overflow-wrap: anywhere;
}
.leg-item svg { width: 22px; height: 12px; display: block; flex: none; }
.leg-item > span { min-width: 0; overflow-wrap: anywhere; }
svg.track, svg.chart { display: block; width: 100%; height: auto; overflow: visible; }
svg text { font-family: inherit; fill: var(--muted); font-variant-numeric: tabular-nums; }
svg text.lbl-ink { fill: var(--ink); font-weight: 600; }
svg text.e { text-anchor: end; }
svg text.m { text-anchor: middle; }
.grid-line { stroke: var(--rule); stroke-width: 1; vector-effect: non-scaling-stroke; }
.axis-line { stroke: var(--axis); stroke-width: 1; vector-effect: non-scaling-stroke; }
.track-connector { stroke: var(--axis); stroke-width: 1.5; vector-effect: non-scaling-stroke; }
.ref-line { stroke: var(--base); stroke-width: 1.5; stroke-dasharray: 5 4; fill: none; vector-effect: non-scaling-stroke; }
.step-dash { stroke: var(--base); stroke-width: 1.5; stroke-dasharray: 2.5 2; fill: none; vector-effect: non-scaling-stroke; }
.pareto-line { stroke: var(--new); stroke-width: 1.5; stroke-dasharray: 4 3; fill: none; vector-effect: non-scaling-stroke; }
.series-new { stroke: var(--new); stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; fill: none; vector-effect: non-scaling-stroke; }
.series-base { stroke: var(--base); stroke-width: 1.5; stroke-linecap: round; stroke-linejoin: round; fill: none; vector-effect: non-scaling-stroke; }
.bound-new { stroke: var(--new); stroke-width: 1.5; stroke-dasharray: 3 3; fill: none; vector-effect: non-scaling-stroke; }
.dot-new { fill: var(--new); stroke: var(--page); stroke-width: 1.5; paint-order: stroke; }
.dot-base { fill: var(--base); stroke: var(--page); stroke-width: 1.5; paint-order: stroke; }
.ring-base { fill: var(--page); stroke: var(--base); stroke-width: 2; vector-effect: non-scaling-stroke; }
.halo-new { fill: none; stroke: var(--new); stroke-width: 2; vector-effect: non-scaling-stroke; }
.tick-base { stroke: var(--base); stroke-width: 2; vector-effect: non-scaling-stroke; }
.bar-new { fill: var(--new); }
.bar-base { fill: var(--base); }
.bar-ctx { fill: var(--base); fill-opacity: 0.45; }
.bar-track-bg { fill: var(--rule); }
.hover-band { fill: transparent; }
.hover-band:hover { fill: var(--muted); fill-opacity: 0.12; }
.metric-strip {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 12px 24px;
  margin-top: 16px;
}
.metric-strip-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
.metric-strip-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.metric-item { min-width: 0; }
.metric-name { font-size: 13px; color: var(--muted); }
.metric-val {
  font-size: 20px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  line-height: 1.2;
  margin: 2px 0;
}
.metric-desc { font-size: 13px; color: var(--muted); line-height: 1.35; }
.mixups-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 20px 32px;
  align-items: start;
}
.matrix-wrap { flex: 1 1 auto; min-width: 0; max-width: 100%; }
table.matrix { width: auto; border-collapse: separate; border-spacing: 2px; }
table.matrix thead th {
  padding: 4px 8px;
  font-size: 13px;
  border-bottom: 1px solid var(--rule);
}
table.matrix tbody th, table.matrix tbody td {
  padding: 4px 8px;
  font-size: 13px;
  border-bottom: 0;
}
table.matrix th:last-child, table.matrix td:last-child { padding-right: 8px; }
table.matrix th.col-lbl { text-align: center; font-weight: 500; }
td.heat {
  text-align: center;
  min-width: 40px;
  background: color-mix(in srgb, var(--new) calc(var(--share, 0) * 35%), transparent);
  color: var(--ink);
}
table.stack-table td.heat { text-align: right; padding: 8px 12px; white-space: nowrap; }
td.heat a {
  display: inline-block;
  min-width: 28px;
  min-height: 24px;
  line-height: 24px;
  color: var(--ink);
  font-weight: 600;
  text-decoration: underline;
  text-underline-offset: 2px;
}
td.heat.zero { color: var(--muted); }
.charts-2 {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 20px 40px;
  align-items: stretch;
}
.multiples-3 {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 20px 32px;
  align-items: stretch;
}
.charts-2 > div, .multiples-3 > div {
  min-width: 0;
  display: flex;
  flex-direction: column;
}
.charts-2 > div > figure, .multiples-3 > div > figure { margin-top: auto; }
.time-panel-solo { max-width: 680px; }
.time-bar .bar-track { height: 8px; border-radius: 1px; }
.nw { white-space: nowrap; }
.curve-fig { max-width: 680px; }
.chart-solo { max-width: 520px; }
.len-fig { max-width: 640px; }
figure { margin: 0; min-width: 0; }
figcaption { margin-top: 6px; font-size: 13px; color: var(--muted); line-height: 1.4; overflow-wrap: anywhere; }
figcaption strong { color: var(--ink); font-weight: 600; }
.time-row {
  display: grid;
  grid-template-columns: 164px minmax(0, 1fr) 96px;
  align-items: center;
  gap: 8px 12px;
  padding: 7px 0;
  border-bottom: 1px solid var(--rule);
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.time-num { text-align: right; color: var(--muted); white-space: nowrap; }
.flip-line {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 24px;
  margin-top: 20px;
  font-variant-numeric: tabular-nums;
}
.flip-line strong { font-weight: 600; }
.section-head {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px 24px;
  margin-bottom: 8px;
}
.section-head h2 { margin: 0; }
.filter-bar {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px 16px;
  border: 0;
  margin: 0;
  padding: 0;
  font-size: 13px;
  color: var(--muted);
}
.filter-opt {
  display: inline-flex;
  align-items: center;
  min-height: 28px;
  padding: 2px;
  cursor: pointer;
  color: var(--muted);
}
.filter-opt:hover span { color: var(--ink); }
.filter-opt:has(input:checked) span {
  color: var(--ink);
  font-weight: 600;
  text-decoration: underline;
  text-decoration-color: var(--new);
  text-decoration-thickness: 2px;
  text-underline-offset: 4px;
}
.filter-opt:has(input:focus-visible) {
  outline: 2px solid var(--link);
  outline-offset: 3px;
  border-radius: 2px;
}
.changes:has(input[value="broken"]:checked) .example-row[data-kind="fixed"] { display: none; }
.changes:has(input[value="fixed"]:checked) .example-row[data-kind="broken"] { display: none; }
.changes:has(input[value="broken"]:checked) .fixed-tail-note { display: none; }
.example-list { list-style: none; margin: 10px 0 0; padding: 0; }
.example-row {
  display: grid;
  grid-template-columns: 120px minmax(0, 1fr);
  gap: 4px 16px;
  padding: 8px 6px;
  border-bottom: 1px solid var(--rule);
  scroll-margin-top: 16px;
}
.example-row:last-child { border-bottom: 0; }
.example-row:target { background: var(--target-bg); }
.example-q { font-size: 13px; font-weight: 600; color: var(--ink); overflow-wrap: anywhere; }
.example-kind, .example-id { display: block; font-size: 13px; font-weight: 500; margin-top: 2px; }
.example-id { color: var(--muted); font-weight: 400; }
.example-text { margin: 0; font-size: 15px; color: var(--ink); max-width: 72ch; overflow-wrap: anywhere; }
.example-meta {
  margin-top: 3px;
  font-size: 13px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
  overflow-wrap: anywhere;
}
.example-meta strong { color: var(--ink); font-weight: 600; }
.diff-list { list-style: none; margin: 12px 0 0; padding: 0; }
.diff-item {
  display: grid;
  grid-template-columns: 160px minmax(0, 1fr);
  gap: 4px 16px;
  padding: 10px 0;
  border-bottom: 1px solid var(--rule);
}
.diff-rule { font-size: 13px; font-weight: 600; color: var(--ink); }
.diff-field { display: block; font-size: 13px; font-weight: 400; color: var(--muted); }
.diff-pair { font-size: 13px; line-height: 1.5; overflow-wrap: anywhere; }
.diff-line { display: grid; grid-template-columns: 52px minmax(0, 1fr); gap: 8px; align-items: baseline; }
.diff-tag, .diff-before { color: var(--muted); }
.diff-after { color: var(--ink); font-weight: 600; }
.label-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
  gap: 4px 24px;
  list-style: none;
  margin: 8px 0 0;
  padding: 0;
  font-size: 13px;
  font-variant-numeric: tabular-nums;
}
.label-grid li {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  padding: 4px 0;
  border-bottom: 1px solid var(--rule);
}
.label-grid span:first-child { overflow-wrap: break-word; }
.label-grid span:last-child { color: var(--muted); white-space: nowrap; }
.input-label { display: block; font-size: 13px; font-weight: 500; color: var(--muted); margin-bottom: 6px; }
textarea {
  display: block;
  width: 100%;
  max-width: 72ch;
  min-height: 120px;
  padding: 12px 0;
  border: 0;
  border-top: 1px solid var(--axis);
  border-bottom: 1px solid var(--axis);
  background: transparent;
  color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  resize: vertical;
}
.form-actions { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 24px; margin-top: 12px; }
button[type="submit"] {
  appearance: none;
  border: 0;
  background: var(--link);
  color: #ffffff;
  font: 600 15px/1 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  padding: 10px 20px;
  min-height: 38px;
  border-radius: 3px;
  cursor: pointer;
}
@media (prefers-color-scheme: dark) {
  button[type="submit"] { color: #191919; }
}
button[type="submit"]:hover { opacity: 0.9; }
.results-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 24px 40px;
  align-items: start;
}
.q-block { min-width: 0; }
.bar-row {
  display: grid;
  grid-template-columns: 96px minmax(0, 1fr) minmax(5.5em, auto);
  align-items: center;
  gap: 8px 12px;
  padding: 6px 0;
  border-bottom: 1px solid var(--rule);
  font-size: 14px;
  font-variant-numeric: tabular-nums;
}
.bar-lbl { color: var(--muted); overflow-wrap: anywhere; }
.bar-lbl.top { color: var(--ink); font-weight: 600; }
.bar-track { height: 8px; background: var(--rule); border-radius: 1px; overflow: hidden; }
.bar-fill { height: 100%; width: calc(var(--share, 0) * 100%); background: var(--base); }
.bar-fill.top { background: var(--new); }
.bar-pct { text-align: right; color: var(--muted); white-space: nowrap; }
.bar-pct.top { color: var(--ink); font-weight: 600; }
pre.code-block {
  margin: 8px 0 0;
  padding: 12px 0;
  border-top: 1px solid var(--rule);
  border-bottom: 1px solid var(--rule);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  line-height: 1.5;
  color: var(--ink);
}
.folded { margin-top: 32px; }
body.compact .folded { margin-top: 20px; }
details { border-top: 1px solid var(--rule); }
details:last-of-type { border-bottom: 1px solid var(--rule); }
summary {
  padding: 11px 4px;
  min-height: 38px;
  cursor: pointer;
  font-size: 13px;
  font-weight: 500;
  color: var(--muted);
  list-style-position: inside;
  margin-left: 0;
}
body.compact summary { padding: 9px 4px; min-height: 36px; }
summary:hover { color: var(--ink); }
.details-body { padding: 8px 0 20px; }
.kv { width: 100%; }
.kv td:first-child { width: 200px; color: var(--muted); font-size: 13px; }
.kv td:last-child { overflow-wrap: anywhere; font-size: 13px; }
.kv tr:last-child td { border-bottom: 0; }
code, pre {
  font-family: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 13px;
}
footer.next-step {
  margin-top: 32px;
  padding-top: 16px;
  border-top: 1px solid var(--rule);
}
body.compact footer.next-step { margin-top: 24px; padding-top: 14px; }
main:has(> .folded:last-child) + footer.next-step,
body.compact main:has(> .folded:last-child) + footer.next-step {
  margin-top: 16px;
  padding-top: 0;
  border-top: 0;
}
.next-label { font-size: 13px; color: var(--muted); margin-bottom: 4px; }
.cmd {
  display: block;
  margin: 4px 0 0;
  color: var(--ink);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
@media (max-width: 960px) {
  th, td, body.compact th, body.compact td { padding: 7px 8px 7px 0; font-size: 13px; }
  th:last-child, td:last-child,
  body.compact th:last-child, body.compact td:last-child { padding-right: 0; }
  th { font-size: 12px; }
  .sub-desc { font-size: 12px; }
  .track-col { width: 220px; min-width: 185px; padding-left: 8px; padding-right: 16px; }
  .track-col-compact { width: 112px; min-width: 108px; padding-left: 4px; padding-right: 8px; }
  .track-col-compact .scale-head { font-size: 10px; }
  .scale-head .mid-tick { display: none; }
  .metric-strip-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 860px) {
  .charts-2, .results-grid { grid-template-columns: 1fr; }
  .multiples-3, .charts-2.curves-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px 24px; }
  .charts-2 > figure, .charts-2 > .seed-box, .charts-2 > .time-panel { max-width: 520px; }
  .charts-2.curves-2 > figure { max-width: none; }
  .matrix-wrap { flex: 1 1 100%; }
  .metric-strip-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 640px) {
  body, body.compact { padding: 24px 16px 40px; }
  h1 { font-size: 24px; }
  .multiples-3, .charts-2.curves-2 { grid-template-columns: 1fr; }
  .metric-strip, .metric-strip-5, .metric-strip-4 {
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px 16px;
  }
  .track-axis-mobile { display: block; }
  table.track-table thead { display: none; }
  table.track-table, table.track-table tbody { display: block; }
  table.track-table tr {
    display: grid;
    grid-template-columns: minmax(0, 1fr) auto;
    gap: 2px 12px;
    padding: 10px 0;
    border-bottom: 1px solid var(--rule);
  }
  table.track-table th, table.track-table td { border: 0; padding: 0; }
  table.track-table th[scope="row"] { grid-column: 1; grid-row: 1; font-size: 15px; color: var(--ink); }
  table.track-table td.acc-cell,
  table.track-table td.delta-cell { grid-column: 2; grid-row: 1; font-size: 15px; text-align: right; }
  table.track-table td.track-col { grid-column: 1 / -1; grid-row: 2; width: auto; min-width: 0; padding: 4px 0 2px; }
  table.track-table td.base-cell {
    grid-column: 1;
    grid-row: 3;
    text-align: left;
    font-size: 13px;
    color: var(--muted);
  }
  table.track-table td.new-cell {
    grid-column: 2;
    grid-row: 3;
    text-align: right;
    font-size: 13px;
    color: var(--ink);
  }
  table.track-table td.base-cell::before { content: "Base: "; }
  table.track-table td.new-cell::before { content: "New: "; color: var(--muted); font-weight: 400; }
  .training-track table.track-table td.base-cell[data-label]::before { content: attr(data-label) ": "; }
  .training-track table.track-table td.new-cell[data-label]::before { content: attr(data-label) ": "; color: var(--muted); font-weight: 400; }
  table.track-table td.ci-cell,
  table.track-table td.support-cell {
    grid-column: 1 / -1;
    grid-row: 4;
    text-align: left;
    font-size: 13px;
    color: var(--muted);
  }
  table.track-table td.ci-cell::before { content: "95 % interval: "; }
  table.track-table td.support-cell::before { content: "Support: "; }
  table.stack-table thead { display: none; }
  table.stack-table, table.stack-table tbody { display: block; }
  table.stack-table tr {
    display: flex;
    flex-wrap: wrap;
    gap: 4px 16px;
    padding: 10px 0;
    border-bottom: 1px solid var(--rule);
  }
  table.stack-table th[scope="row"] {
    flex: 1 0 100%;
    max-width: 100%;
    min-width: 0;
    border: 0;
    padding: 0 0 2px;
    font-size: 15px;
    color: var(--ink);
    white-space: normal;
    overflow-wrap: anywhere;
  }
  table.stack-table td { border: 0; padding: 0; text-align: left; font-size: 13px; overflow-wrap: anywhere; }
  table.stack-table td.num { white-space: nowrap; }
  table.stack-table td.action-col,
  table.stack-table td.track-col { flex: 1 0 100%; width: auto; min-width: 0; }
  table.stack-table td.action-col { color: var(--muted); }
  table.stack-table td.heat { background: transparent; padding: 0; }
  table.stack-table td[data-label]::before { content: attr(data-label) ": "; color: var(--muted); font-weight: 400; }
  table.matrix { width: 100%; table-layout: fixed; }
  table.matrix thead th,
  table.matrix tbody th,
  table.matrix tbody td,
  table.matrix th:last-child,
  table.matrix td:last-child {
    padding: 4px 3px;
    font-size: 12px;
    white-space: normal;
    overflow-wrap: anywhere;
  }
  table.matrix td.heat,
  table.matrix td.heat a { min-width: 0; }
  .example-row, .diff-item { grid-template-columns: minmax(0, 1fr); gap: 4px; }
  .time-row { grid-template-columns: 1fr auto; }
  .time-row > span:first-child { grid-column: 1; grid-row: 1; }
  .time-row .time-num { grid-column: 2; grid-row: 1; }
  .time-row .time-bar { grid-column: 1 / -1; grid-row: 2; }
  .bar-row { grid-template-columns: 84px minmax(0, 1fr) minmax(5.2em, auto); }
}
@page { margin: 0.5in; }
@media print {
  :root {
    --page: #ffffff;
    --ink: #191919;
    --muted: #555555;
    --base: #767676;
    --new: #257de0;
    --link: #1b64be;
    --good: #0a7d1f;
    --bad: #c42b2c;
    --warn: #8a5a00;
    --rule: #dcdcdc;
    --axis: #aaaaaa;
  }
  * { print-color-adjust: exact; -webkit-print-color-adjust: exact; }
  body, body.compact { padding: 0; max-width: none; font-size: 11.5px; line-height: 1.42; }
  header, body.compact header { margin-bottom: 14px; }
  main > section, body.compact main > section { margin-top: 18px; }
  h1 { font-size: 21px; }
  h2 { font-size: 15px; margin-bottom: 6px; }
  h2, h3, .section-head, summary, .details-body > h3 + p.note, .track-legend, .next-label {
    break-after: avoid;
    page-break-after: avoid;
  }
  .scroll { overflow: visible; }
  thead { display: table-header-group; }
  table { font-size: 11px; }
  th { font-size: 10px; }
  tbody th[scope="row"] { font-size: 11px; }
  th, td, body.compact th, body.compact td { padding: 4px 8px 4px 0; }
  th:last-child, td:last-child,
  body.compact th:last-child, body.compact td:last-child { padding-right: 0; }
  .track-col { width: 205px; min-width: 165px; padding-left: 8px; padding-right: 14px; }
  .track-col-compact { width: 112px; min-width: 108px; padding-left: 4px; padding-right: 10px; }
  .track-col-compact .scale-head { font-size: 10px; }
  .scale-head .mid-tick { display: none; }
  .kv td:first-child { width: 140px; }
  code, pre { font-size: 10.5px; }
  .metric-strip-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
  .metric-strip-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
  .multiples-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px 16px; }
  .charts-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px 24px; }
  .results-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px 20px; }
  .label-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); font-size: 11px; }
  figure, tr, .matrix-wrap, .example-row, .diff-item, .metric-strip,
  .charts-2 > div, .multiples-3 > div, .training-track, footer.next-step { break-inside: avoid; page-break-inside: avoid; }
  .filter-bar, button[type="submit"] { display: none; }
  .changes .example-row[data-kind="fixed"],
  .changes .example-row[data-kind="broken"] { display: grid !important; }
  .fixed-tail-note { display: block !important; }
  textarea { resize: none; min-height: 70px; font-size: 12px; }
  details::details-content { content-visibility: visible; display: block; }
  summary, body.compact summary {
    list-style: none;
    margin-left: 0;
    padding: 8px 0 4px;
    min-height: 0;
    font-weight: 600;
    color: var(--ink);
  }
  summary::-webkit-details-marker { display: none; }
  .details-body { padding: 4px 0 10px; }
  .details-body table tbody tr:last-child td,
  .details-body table tbody tr:last-child th,
  .details-body .example-list li:last-child { border-bottom: 0; }
  .folded details:last-of-type .details-body { padding-bottom: 0; }
  .folded, body.compact .folded { margin-top: 16px; }
  footer.next-step, body.compact footer.next-step { margin-top: 14px; padding-top: 10px; }
  main:has(> .folded:last-child) + footer.next-step,
  body.compact main:has(> .folded:last-child) + footer.next-step {
    margin-top: 12px;
    padding-top: 0;
    border-top: 0;
  }
  a[href^="#"] { text-decoration: none; }
}
"##;

// ============================================================================
// Escaping, identifiers, BiDi, and Content Security Policy
// ============================================================================

/// The single HTML and SVG escaping function for all untrusted text and quoted attributes.
///
/// Strips ANSI escape sequences, converts control characters and Unicode BiDi override
/// characters to spaces via [`clean`], replaces XML non-characters (`U+FFFE`/`U+FFFF`) with
/// `U+FFFD`, and escapes `&`, `<`, `>`, `"`, and `'`.
pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in clean(s).chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '\u{fffe}' | '\u{ffff}' => out.push('\u{fffd}'),
            c => out.push(c),
        }
    }
    out
}

/// Escapes an identifier (question name, label, model ID, path) and inserts `<wbr/>` break
/// opportunities after `_` (and after `/` or `-` inside long unbroken tokens) so narrow
/// viewports wrap cleanly at token boundaries without single-character orphans.
pub fn ident(s: &str) -> String {
    let escaped = escape(s);
    let mut out = String::with_capacity(escaped.len() + 16);
    for (idx, part) in escaped.split(' ').enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        let long = part.chars().count() > 24;
        for (pos, ch) in part.char_indices() {
            let next_pos = pos + ch.len_utf8();
            out.push(ch);
            // Only break between real identifier/path characters (Unicode alnum, never inside HTML entities or `</tag>`).
            let prev_alnum = part[..pos]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric);
            let next_alnum = part[next_pos..]
                .chars()
                .next()
                .is_some_and(char::is_alphanumeric);
            let after_break =
                prev_alnum && next_alnum && (ch == '_' || (long && (ch == '/' || ch == '-')));
            if after_break {
                out.push_str("<wbr/>");
            }
        }
    }
    out
}

/// Escapes multiline text for `<pre><code>` or `<textarea>`, preserving line breaks while passing
/// every line through [`escape`].
pub fn multiline(s: &str) -> String {
    s.split('\n').map(escape).collect::<Vec<_>>().join("\n")
}

/// Wraps untrusted inline text in `<bdi>` so mixed LTR/RTL tokens keep natural direction.
pub fn bdi(s: &str) -> String {
    format!("<bdi>{}</bdi>", escape(s))
}

/// Returns true if `s` contains any right-to-left script character (Arabic, Hebrew, etc.).
fn has_rtl(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '\u{0590}'..='\u{08FF}' | '\u{FB1D}'..='\u{FDFF}' | '\u{FE70}'..='\u{FEFF}'
        )
    })
}

/// Escapes an identifier with `<wbr/>` break hints and isolates any RTL text in `<bdi>` so mixed
/// RTL names + ASCII `_hash` suffixes and ` · `-separated provenance entries never scramble.
fn ident_bidi(s: &str) -> String {
    if !has_rtl(s) {
        return ident(s);
    }
    let format_seg = |seg: &str| -> String {
        if !has_rtl(seg) {
            return ident(seg);
        }
        // Keep trailing `_<ascii-alnum>` (e.g. `_998877665544` run-ID hash) in outer LTR order
        // after the isolated RTL name so digits never jump to the visual left of Arabic text.
        if let Some((head, tail)) = seg.rsplit_once('_')
            && has_rtl(head)
            && !tail.is_empty()
            && tail.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return format!("<bdi>{}</bdi>_<wbr/>{}", ident(head), ident(tail));
        }
        format!("<bdi>{}</bdi>", ident(seg))
    };
    if s.contains(" · ") {
        s.split(" · ")
            .map(format_seg)
            .collect::<Vec<_>>()
            .join(" · ")
    } else {
        format_seg(s)
    }
}

fn insert_long_wbr(tok: &str) -> String {
    if tok.chars().count() <= 20 {
        return tok.to_string();
    }
    let chars: Vec<char> = tok.chars().collect();
    let mut out = String::with_capacity(tok.len() + 24);
    let mut in_entity = false;
    for (idx, &ch) in chars.iter().enumerate() {
        out.push(ch);
        if ch == '&' {
            in_entity = true;
            continue;
        }
        if in_entity {
            if ch == ';' {
                in_entity = false;
            }
            continue;
        }
        if matches!(ch, '_' | '/' | '-')
            && idx > 0
            && idx + 1 < chars.len()
            && chars[idx - 1].is_alphanumeric()
            && chars[idx + 1].is_alphanumeric()
        {
            out.push_str("<wbr/>");
        }
    }
    out
}

fn bind_unit_pair(num_tok: &str, unit_tok: &str) -> Option<String> {
    let unit = ["%", "ms", "¢", "pts"]
        .into_iter()
        .find(|u| unit_tok.starts_with(u))?;
    let unit_tail = &unit_tok[unit.len()..];
    if !unit_tail
        .chars()
        .all(|c| matches!(c, ')' | ']' | ',' | '.' | ';' | ':'))
    {
        return None;
    }
    let lead_len = num_tok
        .bytes()
        .take_while(|b| matches!(b, b'(' | b'['))
        .count();
    let (prefix, core) = num_tok.split_at(lead_len);
    if core.is_empty()
        || !core.bytes().last().is_some_and(|b| b.is_ascii_digit())
        || !core
            .chars()
            .all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | '+' | '-' | '±'))
    {
        return None;
    }
    let close_len = unit_tail
        .bytes()
        .take_while(|b| matches!(b, b')' | b']'))
        .count();
    let (close, after) = unit_tail.split_at(close_len);
    if !prefix.is_empty() && !close.is_empty() {
        Some(format!(
            "<span class=\"nu\">{prefix}{core} {unit}{close}</span>{after}"
        ))
    } else {
        Some(format!(
            "{prefix}<span class=\"nu\">{core} {unit}{close}</span>{after}"
        ))
    }
}

/// Escapes inline prose via [`escape`], inserts `<wbr/>` after `_`/`/`/`-` inside long tokens
/// (`> 20` characters) so narrow viewports wrap at word boundaries instead of mid-word, and
/// binds `<number> %` / `ms` / `¢` / `pts` pairs in `<span class="nu">` so units never detach.
pub fn prose(s: &str) -> String {
    let escaped = escape(s);
    let tokens: Vec<&str> = escaped.split(' ').collect();
    let mut out = String::with_capacity(escaped.len() + 32);
    let mut i = 0;
    while i < tokens.len() {
        if i > 0 {
            out.push(' ');
        }
        if i + 1 < tokens.len()
            && let Some(bound) = bind_unit_pair(tokens[i], tokens[i + 1])
        {
            out.push_str(&bound);
            i += 2;
            continue;
        }
        if has_rtl(tokens[i]) {
            let mut run = insert_long_wbr(tokens[i]);
            i += 1;
            while i < tokens.len() && has_rtl(tokens[i]) {
                run.push(' ');
                run.push_str(&insert_long_wbr(tokens[i]));
                i += 1;
            }
            let _ = write!(out, "<bdi>{run}</bdi>");
        } else {
            out.push_str(&insert_long_wbr(tokens[i]));
            i += 1;
        }
    }
    out
}

/// Wraps an LTR token (order ID, API path, code identifier) in `<bdi dir="ltr">`.
pub fn bdi_ltr(s: &str) -> String {
    format!("<bdi dir=\"ltr\">{}</bdi>", escape(s))
}

/// Wraps user-supplied prose text in `<p class="..." dir="auto">`.
pub fn user_text_p(class: &str, text: &str) -> String {
    format!(
        "<p class=\"{}\" dir=\"auto\">{}</p>",
        escape(class),
        escape(text)
    )
}

/// Builds a safe ASCII HTML fragment ID (`[a-zA-Z0-9_-]`) from arbitrary untrusted parts.
///
/// Always appends a short deterministic hash when any part contains non-ASCII-identifier chars
/// so distinct labels never collide and hostile strings can never inject attributes or URLs.
pub fn anchor_id(prefix: &str, parts: &[&str]) -> String {
    let mut out = String::new();
    let mut needs_hash = false;
    let push_slug = |dst: &mut String, src: &str, dirty: &mut bool| {
        for c in src.chars().take(32) {
            if c.is_ascii_alphanumeric() || c == '_' {
                dst.push(c);
            } else {
                *dirty = true;
                if !dst.ends_with('-') {
                    dst.push('-');
                }
            }
        }
        if src.chars().count() > 32 {
            *dirty = true;
        }
    };
    push_slug(&mut out, prefix, &mut needs_hash);
    if out.is_empty() || !out.as_bytes()[0].is_ascii_alphabetic() {
        out.insert_str(0, "id-");
        needs_hash = true;
    }
    for part in parts {
        out.push('-');
        push_slug(&mut out, part, &mut needs_hash);
    }
    if needs_hash {
        let mut h = Sha256::new();
        h.update(prefix.as_bytes());
        for part in parts {
            h.update(b"\0");
            h.update(part.as_bytes());
        }
        let digest = h.finalize();
        out.push('-');
        for b in &digest[..4] {
            let _ = write!(out, "{b:02x}");
        }
    }
    out
}

/// Base64-encoded SHA-256 digest of a constant inline script for CSP `'sha256-...'`.
pub fn script_sha256(script: &str) -> String {
    let digest = Sha256::digest(script.as_bytes());
    base64_encode(&digest)
}

/// Strict Content Security Policy allowing ONLY the exact constant `script` (by SHA-256 digest)
/// and same-origin requests (`connect-src 'self'`), for the interactive `lemmata serve` page.
pub fn csp_for_script(script: &str) -> String {
    format!(
        "default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{}'; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'",
        script_sha256(script)
    )
}

/// Renders a `<meta http-equiv="Content-Security-Policy" .../>` tag for `policy`.
///
/// Passes `policy` through [`escape`] and restores single quotes inside the double-quoted
/// attribute so CSP keywords (`'none'`, `'unsafe-inline'`, `'sha256-...'`) stay verbatim.
pub fn csp_meta(policy: &str) -> String {
    let safe = escape(policy).replace("&#39;", "'");
    format!("<meta http-equiv=\"Content-Security-Policy\" content=\"{safe}\"/>")
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

// ============================================================================
// Number and unit formatters
// ============================================================================

fn normalize_zero(v: f64, eps: f64) -> f64 {
    if v.abs() < eps { 0.0 } else { v }
}

/// Formats a share in `0.0..=1.0` as `79.4 %` (1 decimal, space, `%`). Non-finite returns `–`.
pub fn fmt_pct(share: f64) -> String {
    if !share.is_finite() {
        return DASH.to_string();
    }
    let pct = normalize_zero(share * 100.0, 0.05);
    format!("{pct:.1} %")
}

/// Formats an optional share as `79.4 %` or `–`.
pub fn fmt_pct_opt(share: Option<f64>) -> String {
    share.map_or_else(|| DASH.to_string(), fmt_pct)
}

/// Formats a 95 % share interval as `72.2 to 85.8 %`.
pub fn fmt_pct_interval(low: f64, high: f64) -> String {
    if !low.is_finite() || !high.is_finite() {
        return DASH.to_string();
    }
    let lo = normalize_zero(low * 100.0, 0.05);
    let hi = normalize_zero(high * 100.0, 0.05);
    format!("{lo:.1} to {hi:.1} %")
}

/// Formats a share change as signed percentage points: `+34.4 pts`, `-1.2 pts`, `0.0 pts`.
pub fn fmt_pts_delta(delta_share: f64) -> String {
    if !delta_share.is_finite() {
        return DASH.to_string();
    }
    let pts = normalize_zero(delta_share * 100.0, 0.05);
    if pts > 0.0 {
        format!("+{pts:.1} pts")
    } else {
        format!("{pts:.1} pts")
    }
}

/// Formats a percentage-point interval: `+24.7 to +45.9 pts`.
pub fn fmt_pts_interval(low_delta: f64, high_delta: f64) -> String {
    if !low_delta.is_finite() || !high_delta.is_finite() {
        return DASH.to_string();
    }
    let fmt_end = |d: f64| {
        let pts = normalize_zero(d * 100.0, 0.05);
        if pts > 0.0 {
            format!("+{pts:.1}")
        } else {
            format!("{pts:.1}")
        }
    };
    format!("{} to {} pts", fmt_end(low_delta), fmt_end(high_delta))
}

/// Formats a loss, F1, ECE, Brier, AURC, MAE, or threshold with 3 decimals (`0.790`).
pub fn fmt_score(value: f64) -> String {
    if !value.is_finite() {
        return DASH.to_string();
    }
    let v = normalize_zero(value, 0.0005);
    if v.abs() >= 1e9 {
        return format!("{v:.4e}");
    }
    format!("{v:.3}")
}

/// Formats an optional 3-decimal score or `–`.
pub fn fmt_score_opt(value: Option<f64>) -> String {
    value.map_or_else(|| DASH.to_string(), fmt_score)
}

/// Formats a signed 3-decimal score change: `+0.428`, `-0.550`, `0.000`.
pub fn fmt_score_delta(delta: f64) -> String {
    if !delta.is_finite() {
        return DASH.to_string();
    }
    let v = normalize_zero(delta, 0.0005);
    if v > 0.0 {
        format!("+{v:.3}")
    } else {
        format!("{v:.3}")
    }
}

/// Formats a signed 3-decimal score interval: `+0.348 to +0.518`.
pub fn fmt_score_interval(low: f64, high: f64) -> String {
    if !low.is_finite() || !high.is_finite() {
        return DASH.to_string();
    }
    format!("{} to {}", fmt_score_delta(low), fmt_score_delta(high))
}

/// Formats a p-value as `< 0.001` when below `0.001`, otherwise 3 decimals (`0.184`).
pub fn fmt_p_value(p: f64) -> String {
    if !p.is_finite() || p < 0.0 {
        return DASH.to_string();
    }
    if p < 0.001 {
        "< 0.001".to_string()
    } else {
        format!("{p:.3}")
    }
}

/// Formats a latency in milliseconds with 1 decimal: `28.1 ms`.
pub fn fmt_ms(ms: f64) -> String {
    if !ms.is_finite() {
        return DASH.to_string();
    }
    let v = normalize_zero(ms, 0.05);
    format!("{v:.1} ms")
}

/// Formats a duration in seconds (`35.2 s` under a minute, otherwise `mm:ss` / `h:mm:ss`).
pub fn fmt_secs(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return DASH.to_string();
    }
    if secs < 60.0 {
        format!("{secs:.1} s")
    } else {
        clock(secs)
    }
}

/// Formats a USD cost: `$0.006` below `$0.01`, `$0.01` / `$1.60` from `$0.01` up, `$0.00` for zero.
pub fn fmt_cost_usd(usd: f64) -> String {
    if !usd.is_finite() {
        return DASH.to_string();
    }
    let sign = if usd < -0.0005 { "-" } else { "" };
    let abs = usd.abs();
    if abs < 0.0005 {
        "$0.00".to_string()
    } else if abs < 0.01 {
        format!("{sign}${abs:.3}")
    } else {
        format!("{sign}${abs:.2}")
    }
}

/// Formats a per-1k serving cost: `0.78 ¢` when under 10 cents, otherwise USD (`$0.64`).
pub fn fmt_cost_per_1k(usd_per_1k: f64) -> String {
    if !usd_per_1k.is_finite() || usd_per_1k < 0.0 {
        return DASH.to_string();
    }
    if usd_per_1k > 0.0 && usd_per_1k < 0.10 {
        format!("{:.2} ¢", usd_per_1k * 100.0)
    } else {
        fmt_cost_usd(usd_per_1k)
    }
}

/// Formats a non-negative integer with comma thousands separators (`1,024`).
pub fn fmt_count(n: u64) -> String {
    let mut text = n.to_string();
    let len = text.len();
    for at in (1..len).rev().filter(|at| (len - at) % 3 == 0) {
        text.insert(at, ',');
    }
    text
}

/// Formats a byte count as `512 B`, `42 KB`, `614 MB`, or `1.5 GB`.
pub fn fmt_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.1} GB", b / GB)
    } else if b >= MB {
        format!("{:.0} MB", b / MB)
    } else if b >= KB {
        format!("{:.0} KB", b / KB)
    } else {
        format!("{bytes} B")
    }
}

/// Plain-language rounded share for 30 px headlines (`0.794` -> `"79 of 100"`).
pub fn fmt_ratio_of_100(share: f64) -> String {
    if !share.is_finite() {
        return DASH.to_string();
    }
    let rounded = (share.clamp(0.0, 1.0) * 100.0).round() as u32;
    format!("{rounded} of 100")
}

// ============================================================================
// Metric glossary & strip
// ============================================================================

/// Returns the canonical plain-language one-line explanation for a metric name.
pub fn metric_glossary(metric: &str) -> Option<&'static str> {
    match metric {
        "Macro-F1" | "macro_f1" => {
            Some("Equal-weight precision-recall score across labels. 1 is perfect.")
        }
        "ECE" | "Validation ECE" | "ece" => Some("How far confidence is from truth. 0 is perfect."),
        "NLL" | "Validation NLL" | "nll" => {
            Some("Log loss on predicted probabilities. Lower is better.")
        }
        "Loss" | "Validation loss" => {
            Some("Training objective on validation data. Lower is better.")
        }
        "Brier" | "brier_score" => Some("Mean squared probability error. 0 is perfect."),
        "AURC" | "aurc" => Some("Error area when deferring unsure answers. Lower is better."),
        "Score MAE" | "score_mae" => Some("Average distance from the true score. 0 is perfect."),
        "p" => Some(
            "Chance of seeing a change this large if both models were equal (lower is stronger evidence).",
        ),
        "Cost / 1k" => Some("Serving cost per 1,000 right answers."),
        "Risk limit" => Some("Maximum predicted error allowed before deferring."),
        "S2 / 1k" => Some("Expected fallback cost per 1,000 items."),
        "Quality score" => {
            Some("Model's confidence in the given label (0 is likely wrong, 1 is clean).")
        }
        _ => None,
    }
}

/// One entry in a plain-language metric glossary strip.
#[derive(Debug, Clone)]
pub struct MetricItem {
    pub name: String,
    pub value: String,
    /// Optional secondary comparison text beside the value (e.g. `"from 0.394"`).
    pub sub_note: Option<String>,
    pub description: String,
}

impl MetricItem {
    /// Builds a `MetricItem` using [`metric_glossary`] when available.
    pub fn new(name: impl Into<String>, value: impl Into<String>) -> Self {
        let name = name.into();
        let description = metric_glossary(&name).unwrap_or("").to_string();
        Self {
            name,
            value: value.into(),
            sub_note: None,
            description,
        }
    }

    pub fn with_description(mut self, desc: impl Into<String>) -> Self {
        self.description = desc.into();
        self
    }

    pub fn with_sub_note(mut self, note: impl Into<String>) -> Self {
        self.sub_note = Some(note.into());
        self
    }
}

/// Renders a horizontal frameless metric glossary strip (name, value, plain 1-line meaning).
pub fn metric_strip(items: &[MetricItem]) -> String {
    if items.is_empty() {
        return String::new();
    }
    let extra_class = match items.len() {
        4 => " metric-strip-4",
        5 => " metric-strip-5",
        _ => "",
    };
    let mut out = format!("<div class=\"metric-strip{extra_class}\">\n");
    for item in items {
        let sub = match &item.sub_note {
            Some(s) if !s.is_empty() => format!(" <span class=\"note\">{}</span>", escape(s)),
            _ => String::new(),
        };
        let desc = if item.description.is_empty() {
            String::new()
        } else {
            format!(
                "<div class=\"metric-desc\">{}</div>",
                escape(&item.description)
            )
        };
        let _ = writeln!(
            out,
            "<div class=\"metric-item\"><div class=\"metric-name\">{}</div>\
             <div class=\"metric-val\">{}{sub}</div>{desc}</div>",
            escape(&item.name),
            escape(&item.value)
        );
    }
    out.push_str("</div>\n");
    out
}

// ============================================================================
// Page frame builder
// ============================================================================

/// Semantic colour tone for verdict words (always paired with a word, never on bare deltas).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Good,
    Bad,
    Warn,
}

impl Tone {
    /// CSS class name for this semantic tone (`"good"`, `"bad"`, `"warn"`).
    pub const fn class(self) -> &'static str {
        match self {
            Self::Good => "good",
            Self::Bad => "bad",
            Self::Warn => "warn",
        }
    }
}

/// A verdict word in the 30 px opening headline (e.g. `Promote.`, `Converged cleanly.`).
#[derive(Debug, Clone)]
pub struct Verdict {
    pub tone: Tone,
    pub word: String,
}

/// A folded `<details>` section placed at the end of a page.
#[derive(Debug, Clone)]
pub struct Details {
    pub summary: String,
    pub body_html: String,
}

/// Shared dictionary-entry HTML page frame.
#[derive(Debug, Clone)]
pub struct Page {
    title: String,
    kicker_left: String,
    kicker_right: String,
    verdict: Option<Verdict>,
    headline: String,
    hint_line: Option<String>,
    lead_note: Option<String>,
    compact: bool,
    sections: Vec<String>,
    folded: Vec<Details>,
    next_commands: Vec<String>,
    nowrap_next_flags: bool,
    constant_script: Option<&'static str>,
}

impl Page {
    /// Starts a new page with its browser title, header kickers, and 30 px plain-language answer.
    pub fn new(
        title: impl Into<String>,
        kicker_left: impl Into<String>,
        kicker_right: impl Into<String>,
        headline: impl Into<String>,
    ) -> Self {
        Self {
            title: title.into(),
            kicker_left: kicker_left.into(),
            kicker_right: kicker_right.into(),
            verdict: None,
            headline: headline.into(),
            hint_line: None,
            lead_note: None,
            compact: false,
            sections: Vec::new(),
            folded: Vec::new(),
            next_commands: Vec::new(),
            nowrap_next_flags: false,
            constant_script: None,
        }
    }

    /// Prefixes the 30 px headline with a verdict word in a semantic colour.
    pub fn verdict(mut self, tone: Tone, word: impl Into<String>) -> Self {
        self.verdict = Some(Verdict {
            tone,
            word: word.into(),
        });
        self
    }

    /// Adds a muted one-line methodological context note below the headline.
    pub fn lead_note(mut self, note: impl Into<String>) -> Self {
        let note = note.into();
        if !note.is_empty() {
            self.lead_note = Some(note);
        }
        self
    }

    /// Adds an amber warning or data-driven hint line below the headline.
    pub fn hint(mut self, hint: impl Into<String>) -> Self {
        let hint = hint.into();
        if !hint.is_empty() {
            self.hint_line = Some(hint);
        }
        self
    }

    /// Enables tighter vertical rhythm (used by `eval` to stay within the 1,800 px height budget).
    pub fn compact(mut self, compact: bool) -> Self {
        self.compact = compact;
        self
    }

    /// Appends a visible `<section>` with an `<h2>` heading.
    pub fn section(
        mut self,
        id: &str,
        heading: impl Into<String>,
        body_html: impl Into<String>,
    ) -> Self {
        let body = body_html.into();
        if !body.is_empty() {
            let sid = anchor_id("sec", &[id]);
            self.sections.push(format!(
                "<section aria-labelledby=\"{sid}\">\n<h2 id=\"{sid}\">{}</h2>\n{body}</section>\n",
                escape(&heading.into())
            ));
        }
        self
    }

    /// Appends a `<section>` whose heading is visually hidden (`sr-only`), e.g. the lead table.
    pub fn section_sr_heading(
        mut self,
        id: &str,
        heading: impl Into<String>,
        body_html: impl Into<String>,
    ) -> Self {
        let body = body_html.into();
        if !body.is_empty() {
            let sid = anchor_id("sec", &[id]);
            self.sections.push(format!(
                "<section aria-labelledby=\"{sid}\">\n<h2 id=\"{sid}\" class=\"sr-only\">{}</h2>\n{body}</section>\n",
                escape(&heading.into())
            ));
        }
        self
    }

    /// Appends a pre-built `<section>` HTML string (such as a filterable `changes` section).
    pub fn raw_section(mut self, section_html: impl Into<String>) -> Self {
        let html = section_html.into();
        if !html.is_empty() {
            self.sections.push(html);
        }
        self
    }

    /// Appends a closed `<details>` section to the folded area at the bottom of `<main>`.
    pub fn details(mut self, summary: impl Into<String>, body_html: impl Into<String>) -> Self {
        let body = body_html.into();
        if !body.is_empty() {
            self.folded.push(Details {
                summary: summary.into(),
                body_html: body,
            });
        }
        self
    }

    /// Appends an exact next-step command to the `Next:` footer.
    pub fn next_cmd(mut self, command: impl Into<String>) -> Self {
        let cmd = command.into();
        if !cmd.is_empty() {
            self.next_commands.push(cmd);
        }
        self
    }

    /// Prevents mid-flag line breaks (`-` / `-schema`, `--` / `file`) inside `Next:` commands.
    pub fn nowrap_next_flags(mut self, enabled: bool) -> Self {
        self.nowrap_next_flags = enabled;
        self
    }

    /// Attaches ONE constant inline `<script>` (allowed strictly by its SHA-256 CSP hash).
    ///
    /// Taking `&'static str` guarantees runtime user data can never be interpolated into a script.
    pub fn constant_script(mut self, script: &'static str) -> Self {
        self.constant_script = Some(script);
        self
    }

    /// Renders the complete standalone HTML document, ending with `\n`.
    pub fn render(&self) -> String {
        let policy = match self.constant_script {
            Some(script) => csp_for_script(script),
            None => CSP_STATIC.to_string(),
        };
        let body_attr = if self.compact {
            " class=\"compact\""
        } else {
            ""
        };
        let mut out = String::with_capacity(STYLE.len() + 2048);
        let _ = write!(
            out,
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n\
             <meta charset=\"utf-8\"/>\n\
             <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"/>\n\
             <meta name=\"color-scheme\" content=\"light dark\"/>\n\
             {}\n\
             <title>{}</title>\n\
             <style>{STYLE}</style>\n\
             </head>\n<body{body_attr}>\n",
            csp_meta(&policy),
            escape(&self.title)
        );
        out.push_str("<header>\n<div class=\"meta\">\n");
        let _ = writeln!(
            out,
            "<span class=\"model-name\">{}</span>",
            ident(&self.kicker_left)
        );
        if !self.kicker_right.is_empty() {
            let _ = writeln!(out, "<span>{}</span>", escape(&self.kicker_right));
        }
        out.push_str("</div>\n<h1>");
        if let Some(v) = &self.verdict {
            let _ = write!(
                out,
                "<span class=\"{}\">{}</span> ",
                v.tone.class(),
                prose(&v.word)
            );
        }
        out.push_str(&prose(&self.headline));
        out.push_str("</h1>\n");
        if let Some(hint) = &self.hint_line {
            let _ = writeln!(out, "<p class=\"hint-line\">{}</p>", prose(hint));
        }
        if let Some(lead) = &self.lead_note {
            let _ = writeln!(out, "<p class=\"lead-note\">{}</p>", prose(lead));
        }
        out.push_str("</header>\n<main>\n");
        for section in &self.sections {
            out.push_str(section);
        }
        if !self.folded.is_empty() {
            out.push_str("<div class=\"folded\">\n");
            for d in &self.folded {
                out.push_str(&details_block(&d.summary, &d.body_html));
            }
            out.push_str("</div>\n");
        }
        out.push_str("</main>\n");
        if !self.next_commands.is_empty() {
            out.push_str("<footer class=\"next-step\">\n<div class=\"next-label\">Next:</div>\n");
            for cmd in &self.next_commands {
                if self.nowrap_next_flags {
                    let rendered = format_cmd_nowrap_flags(cmd);
                    let _ = writeln!(out, "<code class=\"cmd\">{rendered}</code>");
                } else {
                    let _ = writeln!(out, "<code class=\"cmd\">{}</code>", escape(cmd));
                }
            }
            out.push_str("</footer>\n");
        }
        if let Some(script) = self.constant_script {
            let _ = writeln!(out, "<script>{script}</script>");
        }
        out.push_str("</body>\n</html>\n");
        out
    }
}

// ============================================================================
// Folded details, disclosure banners, tables, and key-value lists
// ============================================================================

/// Renders a single closed `<details>` disclosure block.
pub fn details_block(summary: &str, body_html: &str) -> String {
    format!(
        "<details>\n<summary>{}</summary>\n<div class=\"details-body\">\n{body_html}</div>\n</details>\n",
        escape(summary)
    )
}

/// Renders the default privacy disclosure when `--html-examples` was not passed.
pub fn examples_omitted_note(kind: &str, rerun_cmd: Option<&str>) -> String {
    let mut out = format!(
        "<p class=\"note\">Row text is omitted by default so this page is safe to share. \
         Re-run with <code class=\"nw\">--html-examples</code> to include {}.</p>\n",
        escape(kind)
    );
    if let Some(cmd) = rerun_cmd {
        let _ = writeln!(out, "<code class=\"cmd\">{}</code>", escape(cmd));
    }
    out
}

/// Like [`examples_omitted_note`], wrapping CLI flags in `<span class="nw">` so narrow widths
/// never break mid-flag (e.g. `--` / `html-examples`).
pub fn examples_omitted_note_nowrap(kind: &str, rerun_cmd: Option<&str>) -> String {
    let mut out = format!(
        "<p class=\"note\">Row text is omitted by default so this page is safe to share. \
         Re-run with <code class=\"nw\">--html-examples</code> to include {}.</p>\n",
        escape(kind)
    );
    if let Some(cmd) = rerun_cmd {
        let _ = writeln!(
            out,
            "<code class=\"cmd\">{}</code>",
            format_cmd_nowrap_flags(cmd)
        );
    }
    out
}

/// Renders the one-line user-row disclosure banner when `--html-examples` is enabled.
pub fn examples_included_note(source_file: &str, shown: usize, total: usize, kind: &str) -> String {
    let truncation = if shown < total {
        format!(
            " Showing {} of {} {} ({} omitted).",
            fmt_count(shown as u64),
            fmt_count(total as u64),
            escape(kind),
            fmt_count((total - shown) as u64)
        )
    } else {
        String::new()
    };
    format!(
        "<p class=\"note\">Includes row text from {} (<code class=\"nw\">--html-examples</code>). \
         Omit <code class=\"nw\">--html-examples</code> to share without user data.{truncation}</p>\n",
        ident(source_file)
    )
}

/// Column definition for [`data_table`].
#[derive(Debug, Clone)]
pub struct TableCol {
    pub header: String,
    pub numeric: bool,
}

impl TableCol {
    pub fn text(header: impl Into<String>) -> Self {
        Self {
            header: header.into(),
            numeric: false,
        }
    }

    pub fn num(header: impl Into<String>) -> Self {
        Self {
            header: header.into(),
            numeric: true,
        }
    }
}

/// One row of a [`data_table`].
#[derive(Debug, Clone, Default)]
pub struct TableRow {
    pub cells: Vec<String>,
    /// Optional plain-language sub-description printed beneath column 0 (`<span class="sub-desc">`).
    pub row_description: Option<String>,
    pub is_summary: bool,
    /// Optional per-cell CSS classes (e.g. `"status-col good"`).
    pub cell_classes: Vec<&'static str>,
}

impl TableRow {
    pub fn new(cells: Vec<String>) -> Self {
        Self {
            cells,
            ..Self::default()
        }
    }

    pub fn summary(mut self) -> Self {
        self.is_summary = true;
        self
    }

    pub fn with_description(mut self, desc: impl Into<String>) -> Self {
        let desc = desc.into();
        if !desc.is_empty() {
            self.row_description = Some(desc);
        }
        self
    }

    pub fn with_cell_classes(mut self, classes: Vec<&'static str>) -> Self {
        self.cell_classes = classes;
        self
    }
}

/// Renders a frameless data table wrapped in a keyboard-focusable `.scroll` region.
///
/// When `stack_mobile` is `true`, uses `.stack-table` with `data-label` attributes so narrow
/// viewports stack every row cleanly with zero horizontal overflow.
pub fn data_table(
    aria_label: &str,
    cols: &[TableCol],
    rows: &[TableRow],
    stack_mobile: bool,
) -> String {
    if cols.is_empty() || rows.is_empty() {
        return String::new();
    }
    let table_cls = if stack_mobile {
        " class=\"stack-table\""
    } else {
        ""
    };
    let mut out = format!(
        "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"{}\">\n\
         <table{table_cls}>\n<thead>\n<tr>",
        escape(aria_label)
    );
    for col in cols {
        let cls = if col.numeric { " class=\"num\"" } else { "" };
        let _ = write!(out, "<th scope=\"col\"{cls}>{}</th>", escape(&col.header));
    }
    out.push_str("</tr>\n</thead>\n<tbody>\n");
    for row in rows {
        let tr_cls = if row.is_summary {
            " class=\"summary-row\""
        } else {
            ""
        };
        let _ = write!(out, "<tr{tr_cls}>");
        for (i, col) in cols.iter().enumerate() {
            let text = row.cells.get(i).map(String::as_str).unwrap_or(DASH);
            let extra = row.cell_classes.get(i).copied().unwrap_or("");
            if i == 0 && !col.numeric {
                let desc = match &row.row_description {
                    Some(d) => format!("<span class=\"sub-desc\">{}</span>", escape(d)),
                    None => String::new(),
                };
                let _ = write!(out, "<th scope=\"row\">{}{desc}</th>", ident_bidi(text));
            } else {
                let mut cls = String::new();
                if col.numeric {
                    cls.push_str("num");
                }
                if !extra.is_empty() {
                    if !cls.is_empty() {
                        cls.push(' ');
                    }
                    cls.push_str(extra);
                }
                let cls_attr = if cls.is_empty() {
                    String::new()
                } else {
                    format!(" class=\"{}\"", escape(&cls))
                };
                let label_attr = if stack_mobile {
                    format!(" data-label=\"{}\"", escape(&col.header))
                } else {
                    String::new()
                };
                let content = if col.numeric {
                    escape(text)
                } else {
                    ident_bidi(text)
                };
                let _ = write!(out, "<td{cls_attr}{label_attr}>{content}</td>");
            }
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table>\n</div>\n");
    out
}

/// Renders a two-column key/value metadata table (`Settings and fingerprints`).
///
/// Each item is `(key, value, as_code)`. When `as_code` is true, the value is wrapped in `<code>`.
pub fn kv_table(rows: &[(String, String, bool)]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let mut out = String::from("<table class=\"kv\">\n<tbody>\n");
    for (k, v, as_code) in rows {
        let val = if *as_code {
            format!("<code>{}</code>", ident_bidi(v))
        } else {
            ident_bidi(v)
        };
        let _ = writeln!(out, "<tr><td>{}</td><td>{val}</td></tr>", ident_bidi(k));
    }
    out.push_str("</tbody>\n</table>\n");
    out
}

// ============================================================================
// Unified dot / interval track row table
// ============================================================================

/// Axis scale for a comparison track row table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackScale {
    /// `0 %  25  50  75  100 %` (accuracies, coverage, shares).
    Percent,
    /// `0.0  0.25  0.5  0.75  1.0` (F1 and 0..1 scores).
    Unit,
}

impl TrackScale {
    fn tick_labels(self) -> [&'static str; 5] {
        match self {
            Self::Percent => ["0 %", "25", "50", "75", "100 %"],
            Self::Unit => ["0.0", "0.25", "0.5", "0.75", "1.0"],
        }
    }
}

/// Visual mark used for the baseline/reference value on a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackBaseStyle {
    /// Hollow grey ring (`compare`, `climb`, `training`).
    Ring,
    /// Vertical grey tick (`eval` majority baseline).
    Tick,
    /// No baseline mark.
    None,
}

/// Legend swatch shape for [`track_legend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegendKind {
    BaseRing,
    BaseTick,
    NewDotInterval,
    NewDot,
    TrainLine,
    ValLine,
    BestStep,
    BoundLine,
    RefLine,
}

/// One legend entry above a track table or chart.
#[derive(Debug, Clone)]
pub struct TrackLegendItem {
    pub kind: LegendKind,
    pub label: String,
}

impl TrackLegendItem {
    pub fn new(kind: LegendKind, label: impl Into<String>) -> Self {
        Self {
            kind,
            label: label.into(),
        }
    }
}

/// Renders an inline legend bar using the exact two-colour SVG marks.
pub fn track_legend(items: &[TrackLegendItem]) -> String {
    if items.is_empty() {
        return String::new();
    }
    let mut out = String::from("<div class=\"track-legend\" aria-hidden=\"true\">\n");
    for item in items {
        let swatch = match item.kind {
            LegendKind::BaseRing => "<circle cx=\"11\" cy=\"6\" r=\"4\" class=\"ring-base\"/>",
            LegendKind::BaseTick => {
                "<line x1=\"11\" y1=\"1\" x2=\"11\" y2=\"11\" class=\"tick-base\"/>"
            }
            LegendKind::NewDotInterval => {
                "<line x1=\"2\" y1=\"6\" x2=\"20\" y2=\"6\" class=\"series-new\"/>\
                 <circle cx=\"11\" cy=\"6\" r=\"3.5\" class=\"dot-new\"/>"
            }
            LegendKind::NewDot => "<circle cx=\"11\" cy=\"6\" r=\"4\" class=\"dot-new\"/>",
            LegendKind::TrainLine => {
                "<line x1=\"2\" y1=\"6\" x2=\"20\" y2=\"6\" class=\"series-base\"/>"
            }
            LegendKind::ValLine => {
                "<line x1=\"2\" y1=\"6\" x2=\"20\" y2=\"6\" class=\"series-new\"/>"
            }
            LegendKind::BestStep => {
                "<line x1=\"11\" y1=\"1\" x2=\"11\" y2=\"11\" class=\"step-dash\"/>"
            }
            LegendKind::BoundLine => {
                "<line x1=\"2\" y1=\"6\" x2=\"20\" y2=\"6\" class=\"bound-new\"/>"
            }
            LegendKind::RefLine => {
                "<line x1=\"2\" y1=\"6\" x2=\"20\" y2=\"6\" class=\"ref-line\"/>"
            }
        };
        let _ = writeln!(
            out,
            "<span class=\"leg-item\"><svg viewBox=\"0 0 22 12\">{swatch}</svg><span>{}</span></span>",
            ident(&item.label)
        );
    }
    out.push_str("</div>\n");
    out
}

/// Extra column cell in a [`TrackRow`].
#[derive(Debug, Clone)]
pub struct TrackCell {
    pub text: String,
    pub class: &'static str,
    pub numeric: bool,
    pub data_label: Option<String>,
}

impl TrackCell {
    pub fn num(text: impl Into<String>, class: &'static str) -> Self {
        Self {
            text: text.into(),
            class,
            numeric: true,
            data_label: None,
        }
    }

    pub fn text(text: impl Into<String>, class: &'static str) -> Self {
        Self {
            text: text.into(),
            class,
            numeric: false,
            data_label: None,
        }
    }

    pub fn with_data_label(mut self, label: impl Into<String>) -> Self {
        self.data_label = Some(label.into());
        self
    }
}

/// One row of a unified comparison track table.
#[derive(Debug, Clone)]
pub struct TrackRow {
    pub label: String,
    /// Primary model value in `0.0..=1.0`.
    pub value: Option<f64>,
    /// Optional 95 % confidence interval `[low, high]` in `0.0..=1.0`.
    pub interval: Option<[f64; 2]>,
    /// Optional baseline/majority value in `0.0..=1.0`.
    pub base: Option<f64>,
    /// Bold summary or winning row.
    pub is_summary: bool,
    /// True draws a blue (`--new`) dot; false draws a grey (`--base`) dot for unselected options.
    pub selected: bool,
    /// Formatted value shown in the primary numeric column (e.g. `"79.4 %"` or `"0.775"`).
    pub value_text: String,
    /// Extra columns rendered after the primary value column (e.g. Base, New, Change, 95 % CI).
    pub extra_cells: Vec<TrackCell>,
    /// Plain-language accessible summary of this track row.
    pub aria_label: String,
}

/// Renders one `viewBox="0 0 320 20"` comparison track SVG.
pub fn track_svg(
    base_style: TrackBaseStyle,
    value: Option<f64>,
    interval: Option<[f64; 2]>,
    base: Option<f64>,
    selected: bool,
    aria_label: &str,
) -> String {
    let to_x = |v: f64| 8.0 + v.clamp(0.0, 1.0) * 304.0;
    let mut out = format!(
        "<svg class=\"track\" viewBox=\"0 0 320 20\" role=\"img\" aria-label=\"{}\">\n",
        escape(aria_label)
    );
    for gx in [8, 84, 160, 236, 312] {
        let _ = writeln!(
            out,
            "<line x1=\"{gx}\" y1=\"0\" x2=\"{gx}\" y2=\"20\" class=\"grid-line\"/>"
        );
    }
    let finite_val = value.filter(|v| v.is_finite());
    let finite_base = base.filter(|v| v.is_finite());
    if let (Some(b), Some(v)) = (finite_base, finite_val)
        && base_style != TrackBaseStyle::None
    {
        let _ = writeln!(
            out,
            "<line x1=\"{:.1}\" y1=\"10\" x2=\"{:.1}\" y2=\"10\" class=\"track-connector\"/>",
            to_x(b),
            to_x(v)
        );
    }
    if let Some(b) = finite_base {
        let bx = to_x(b);
        match base_style {
            TrackBaseStyle::Ring => {
                let _ = writeln!(
                    out,
                    "<circle cx=\"{bx:.1}\" cy=\"10\" r=\"4.5\" class=\"ring-base\"/>"
                );
            }
            TrackBaseStyle::Tick => {
                let _ = writeln!(
                    out,
                    "<line x1=\"{bx:.1}\" y1=\"3\" x2=\"{bx:.1}\" y2=\"17\" class=\"tick-base\"/>"
                );
            }
            TrackBaseStyle::None => {}
        }
    }
    if let Some([lo, hi]) = interval
        && lo.is_finite()
        && hi.is_finite()
    {
        let line_cls = if selected {
            "series-new"
        } else {
            "series-base"
        };
        let _ = writeln!(
            out,
            "<line x1=\"{:.1}\" y1=\"10\" x2=\"{:.1}\" y2=\"10\" class=\"{line_cls}\"/>",
            to_x(lo.min(hi)),
            to_x(lo.max(hi))
        );
    }
    if let Some(v) = finite_val {
        let dot_cls = if selected { "dot-new" } else { "dot-base" };
        let _ = writeln!(
            out,
            "<circle cx=\"{:.1}\" cy=\"10\" r=\"4.5\" class=\"{dot_cls}\"/>",
            to_x(v)
        );
    }
    out.push_str("</svg>");
    out
}

/// Renders a complete comparison track table with aligned header ticks and mobile scale strip.
///
/// `value_heading` can be empty when all numeric columns are provided in `extra_cells`
/// (for instance `compare`'s `Base | New | Change | 95 % interval` layout).
pub fn track_table(
    row_heading: &str,
    scale: TrackScale,
    base_style: TrackBaseStyle,
    value_heading: Option<&str>,
    extra_headings: &[(&str, bool)],
    rows: &[TrackRow],
) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let ticks = scale.tick_labels();
    let mut out = format!(
        "<div class=\"track-axis-mobile\" aria-hidden=\"true\">\
         <span>{}</span><span>{}</span><span>{}</span><span>{}</span><span>{}</span></div>\n",
        ticks[0], ticks[1], ticks[2], ticks[3], ticks[4]
    );
    out.push_str("<table class=\"track-table\">\n<thead>\n<tr>");
    let _ = write!(out, "<th scope=\"col\">{}</th>", escape(row_heading));
    let _ = write!(
        out,
        "<th scope=\"col\" class=\"track-col\">\
         <div class=\"scale-head\" aria-hidden=\"true\">\
         <span>{}</span><span class=\"mid-tick\">{}</span><span>{}</span>\
         <span class=\"mid-tick\">{}</span><span>{}</span>\
         </div></th>",
        ticks[0], ticks[1], ticks[2], ticks[3], ticks[4]
    );
    if let Some(vh) = value_heading {
        let _ = write!(out, "<th scope=\"col\" class=\"num\">{}</th>", escape(vh));
    }
    for (heading, numeric) in extra_headings {
        let cls = if *numeric { " class=\"num\"" } else { "" };
        let _ = write!(out, "<th scope=\"col\"{cls}>{}</th>", escape(heading));
    }
    out.push_str("</tr>\n</thead>\n<tbody>\n");
    for row in rows {
        let tr_cls = if row.is_summary {
            " class=\"summary-row\""
        } else {
            ""
        };
        let _ = write!(
            out,
            "<tr{tr_cls}><th scope=\"row\">{}</th>",
            ident(&row.label)
        );
        let _ = write!(
            out,
            "<td class=\"track-col\">{}</td>",
            track_svg(
                base_style,
                row.value,
                row.interval,
                row.base,
                row.selected,
                &row.aria_label
            )
        );
        if value_heading.is_some() {
            let _ = write!(
                out,
                "<td class=\"num acc-cell\">{}</td>",
                escape(&row.value_text)
            );
        }
        for cell in &row.extra_cells {
            let mut cls = String::new();
            if cell.numeric {
                cls.push_str("num");
            }
            if !cell.class.is_empty() {
                if !cls.is_empty() {
                    cls.push(' ');
                }
                cls.push_str(cell.class);
            }
            let cls_attr = if cls.is_empty() {
                String::new()
            } else {
                format!(" class=\"{}\"", escape(&cls))
            };
            let dl_attr = match &cell.data_label {
                Some(dl) => format!(" data-label=\"{}\"", escape(dl)),
                None => String::new(),
            };
            let _ = write!(out, "<td{cls_attr}{dl_attr}>{}</td>", escape(&cell.text));
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table>\n");
    out
}

// ============================================================================
// Confusion / mix-up heat table & high-cardinality pairs
// ============================================================================

/// A confusion matrix for one question (`<= 10` labels).
#[derive(Debug, Clone)]
pub struct ConfusionMatrix {
    pub title: String,
    pub labels: Vec<String>,
    /// `counts[truth_idx][pred_idx]`.
    pub counts: Vec<Vec<usize>>,
    /// When `Some(question_id)`, off-diagonal non-zero cells link to `#err-...` wrong answers.
    pub link_question: Option<String>,
}

/// Renders a frameless confusion / mix-up heat table (`<= 35 %` blue tint, dark readable links).
pub fn confusion_matrix(m: &ConfusionMatrix) -> String {
    if m.labels.is_empty() || m.counts.len() != m.labels.len() {
        return String::new();
    }
    let mut out = format!(
        "<div class=\"matrix-wrap\">\n<h3>{}</h3>\n\
         <div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"{} mix-up matrix\">\n\
         <table class=\"matrix\">\n<thead>\n<tr><th scope=\"col\">Right \\ Pred</th>",
        ident(&m.title),
        escape(&m.title)
    );
    for lbl in &m.labels {
        let _ = write!(
            out,
            "<th scope=\"col\" class=\"col-lbl\" dir=\"auto\">{}</th>",
            ident(lbl)
        );
    }
    out.push_str("</tr>\n</thead>\n<tbody>\n");
    for (r, truth) in m.labels.iter().enumerate() {
        let row = &m.counts[r];
        let sum: usize = row.iter().sum();
        let _ = write!(
            out,
            "<tr><th scope=\"row\" dir=\"auto\">{}</th>",
            ident(truth)
        );
        for (c, pred) in m.labels.iter().enumerate() {
            let count = row.get(c).copied().unwrap_or(0);
            let share = if sum > 0 {
                (count as f64 / sum as f64).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let zero_cls = if count == 0 { " zero" } else { "" };
            let cell_body = if r != c
                && count > 0
                && let Some(qid) = &m.link_question
            {
                let id = anchor_id("err", &[qid, truth, pred]);
                format!("<a href=\"#{id}\">{}</a>", fmt_count(count as u64))
            } else {
                fmt_count(count as u64)
            };
            let _ = write!(
                out,
                "<td class=\"heat{zero_cls}\" style=\"--share:{share:.3}\">{cell_body}</td>"
            );
        }
        out.push_str("</tr>\n");
    }
    out.push_str("</tbody>\n</table>\n</div>\n</div>\n");
    out
}

/// One top mix-up pair for high-cardinality questions (`> 10` labels).
#[derive(Debug, Clone)]
pub struct MixupPair {
    pub truth: String,
    pub predicted: String,
    pub count: usize,
    /// Fraction of the true label's support (`0.0..=1.0`).
    pub share_of_truth: f64,
    /// Optional anchor ID to jump to wrong answers.
    pub href_id: Option<String>,
}

/// Renders a top mix-up pairs table (replacing `N x N` matrices when there are `> 10` labels).
pub fn top_mixup_pairs(pairs: &[MixupPair], aria_label: &str) -> String {
    if pairs.is_empty() {
        return String::new();
    }
    let max_count = pairs.iter().map(|p| p.count).max().unwrap_or(1).max(1) as f64;
    let mut out = format!(
        "<div class=\"scroll\" tabindex=\"0\" role=\"region\" aria-label=\"{}\">\n\
         <table class=\"stack-table\">\n<thead>\n<tr>\
         <th scope=\"col\">Right label</th>\
         <th scope=\"col\">Predicted label</th>\
         <th scope=\"col\" class=\"num\">Wrong</th>\
         <th scope=\"col\" class=\"num\">Share of right</th>\
         </tr>\n</thead>\n<tbody>\n",
        escape(aria_label)
    );
    for p in pairs {
        let heat = (p.count as f64 / max_count).clamp(0.0, 1.0);
        let count_str = fmt_count(p.count as u64);
        let count_html = match &p.href_id {
            Some(id) => format!("<a href=\"#{}\">{count_str}</a>", escape(id)),
            None => count_str,
        };
        let _ = writeln!(
            out,
            "<tr><th scope=\"row\">{}</th>\
             <td data-label=\"Predicted\">{}</td>\
             <td class=\"heat\" style=\"--share:{heat:.3}\" data-label=\"Wrong\">{count_html}</td>\
             <td class=\"num\" data-label=\"Share\">{}</td></tr>",
            ident(&p.truth),
            ident(&p.predicted),
            escape(&fmt_pct(p.share_of_truth))
        );
    }
    out.push_str("</tbody>\n</table>\n</div>\n");
    out
}

// ============================================================================
// Pure-CSS filterable example / wrong / changed answer lists
// ============================================================================

/// One filter option in a pure-CSS `:has()` radio filter bar.
#[derive(Debug, Clone)]
pub struct FilterOption {
    pub value: String,
    pub label: String,
    pub checked: bool,
}

/// One row in a wrong-answer, changed-answer, or suspicious-label list.
#[derive(Debug, Clone)]
pub struct ExampleRow {
    pub id: Option<String>,
    pub question: String,
    /// Optional sub-label beneath the question (e.g. `("broken", Some(Tone::Bad))` or item ID).
    pub badge: Option<(String, Option<Tone>)>,
    /// Optional `data-kind` value matched by the pure-CSS filter bar (`"broken"` / `"fixed"`).
    pub data_kind: Option<String>,
    pub text: String,
    /// Raw (unescaped) metadata pairs `(prefix, bold_value)` rendered beneath the text.
    ///
    /// [`example_list`] automatically escapes `prefix` and `bold_value` via [`prose`] (which
    /// isolates any RTL tokens/runs inside `<bdi>` while keeping trailing numeric suffixes like
    /// `(100.0 %)` in natural LTR order), so callers must pass plain text (do not pre-escape).
    pub meta_segments: Vec<(String, Option<String>)>,
}

/// Renders a list of user-row examples with `dir="auto"` on every user text.
///
/// Each item in `meta_segments` is a raw `(prefix, bold_value)` pair joined by ` · `;
/// `example_list` escapes all values automatically.
pub fn example_list(rows: &[ExampleRow]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let mut out = String::from("<ol class=\"example-list\">\n");
    for row in rows {
        let id_attr = match &row.id {
            Some(id) => format!(" id=\"{}\"", escape(id)),
            None => String::new(),
        };
        let kind_attr = match &row.data_kind {
            Some(k) => format!(" data-kind=\"{}\"", escape(k)),
            None => String::new(),
        };
        let badge_html = match &row.badge {
            Some((txt, Some(tone))) => {
                format!(
                    "<span class=\"example-kind {}\">{}</span>",
                    tone.class(),
                    escape(txt)
                )
            }
            Some((txt, None)) => format!("<span class=\"example-id\">{}</span>", escape(txt)),
            None => String::new(),
        };
        let mut meta = String::new();
        for (idx, (prefix, bold)) in row.meta_segments.iter().enumerate() {
            if idx > 0 {
                meta.push_str(" · ");
            }
            meta.push_str(&prose(prefix));
            if let Some(val) = bold {
                let _ = write!(meta, "<strong>{}</strong>", prose(val));
            }
        }
        let _ = writeln!(
            out,
            "<li class=\"example-row\"{id_attr}{kind_attr}>\
             <div class=\"example-q\">{}{badge_html}</div>\
             <div><p class=\"example-text\" dir=\"auto\">{}</p>\
             <div class=\"example-meta\">{meta}</div></div></li>",
            ident(&row.question),
            escape(&row.text)
        );
    }
    out.push_str("</ol>\n");
    out
}

/// Renders a pure-CSS `:has()` radio filter bar (zero JavaScript).
pub fn filter_bar(legend: &str, group_name: &str, options: &[FilterOption]) -> String {
    if options.is_empty() {
        return String::new();
    }
    let mut out = format!(
        "<fieldset class=\"filter-bar\"><legend class=\"sr-only\">{}</legend><span>Show:</span>",
        escape(legend)
    );
    for opt in options {
        let checked = if opt.checked { " checked=\"\"" } else { "" };
        let _ = write!(
            out,
            "<label class=\"filter-opt\"><input class=\"sr-only\" type=\"radio\" name=\"{}\" value=\"{}\"{checked}/><span>{}</span></label>",
            escape(group_name),
            escape(&opt.value),
            escape(&opt.label)
        );
    }
    out.push_str("</fieldset>");
    out
}

// ============================================================================
// Horizontal proportion / time-breakdown bars
// ============================================================================

/// One row of a horizontal proportion or time-breakdown bar list.
#[derive(Debug, Clone)]
pub struct ProportionRow {
    pub label: String,
    /// Fraction in `0.0..=1.0`.
    pub share: f64,
    pub value_text: String,
    /// True draws a blue (`--new`) fill; false draws a grey (`--base`) fill.
    pub highlight: bool,
    pub aria_label: String,
}

/// Renders a single fixed-height horizontal meter bar (`8 px` across desktop, mobile, and print).
pub fn meter_bar(share: f64, highlight: bool, aria_label: &str) -> String {
    let s = if share.is_finite() {
        share.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cls = if highlight {
        "bar-fill top"
    } else {
        "bar-fill"
    };
    format!(
        "<div class=\"bar-track\" role=\"img\" aria-label=\"{}\">\
         <div class=\"{cls}\" style=\"--share:{s:.4}\"></div></div>",
        escape(aria_label)
    )
}

fn format_cmd_nowrap_flags(cmd: &str) -> String {
    let mut out = String::with_capacity(cmd.len() + 32);
    for (idx, tok) in cmd.split(' ').enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        if tok.starts_with('-') && tok.len() <= 20 && tok.len() >= 2 {
            let _ = write!(out, "<span class=\"nw\">{}</span>", escape(tok));
        } else {
            out.push_str(&escape(tok));
        }
    }
    out
}

/// Renders a stack of horizontal proportion / time-breakdown bars.
pub fn proportion_bars(rows: &[ProportionRow]) -> String {
    if rows.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for row in rows {
        let _ = writeln!(
            out,
            "<div class=\"time-row\"><span>{}</span><div class=\"time-bar\">{}</div>\
             <span class=\"time-num\">{}</span></div>",
            escape(&row.label),
            meter_bar(row.share, row.highlight, &row.aria_label),
            escape(&row.value_text)
        );
    }
    out
}

// ============================================================================
// Inline SVG charts (strictly two-colour: grey --base & blue --new)
// ============================================================================

/// Axis unit formatting for SVG charts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChartUnit {
    /// Shares `0.0..=1.0` formatted as `0 %`, `25`, `50`, `75`, `100 %`.
    Percent,
    /// Floating-point values (losses, scores, latencies).
    Number,
    /// Integer counts (steps, tokens, rows).
    Count,
}

fn drawable(v: f64) -> bool {
    v.is_finite() && v.abs() < 1e100
}

/// Thins a long series to at most 1,000 points, keeping the min and max of every chunk so peaks stay.
pub fn thin_points(points: &[(f64, f64)]) -> Vec<(f64, f64)> {
    if points.len() <= 1000 {
        return points.to_vec();
    }
    let ends = |part: &[(f64, f64)]| {
        let by = |a: &usize, b: &usize| part[*a].1.total_cmp(&part[*b].1);
        let low = (0..part.len()).min_by(by).unwrap_or(0);
        let high = (0..part.len()).max_by(by).unwrap_or(0);
        [part[low.min(high)], part[low.max(high)]]
    };
    points
        .chunks(points.len().div_ceil(500))
        .flat_map(ends)
        .collect()
}

fn char_width_est(c: char) -> f64 {
    match c {
        '\u{200e}' | '\u{200f}' => 0.0,
        '\u{1100}'.. => 12.5,
        c if c.is_uppercase() => 8.2,
        _ => 6.8,
    }
}

fn text_width_est(s: &str) -> f64 {
    s.chars().map(char_width_est).sum()
}

/// Cleans and truncates `s` so its estimated SVG width fits within `max_px`, keeping an ellipsis
/// when shortened. Guarantees emitted `<text>` stays inside its SVG `viewBox`.
fn fit_svg_text(s: &str, max_px: f64) -> String {
    let cleaned = clean(s);
    if max_px <= 12.0 || cleaned.is_empty() {
        return String::new();
    }
    if text_width_est(&cleaned) <= max_px {
        return cleaned;
    }
    let ellipsis_w = char_width_est('…');
    let budget = (max_px - ellipsis_w).max(0.0);
    let mut out = String::new();
    let mut used = 0.0;
    for ch in cleaned.chars() {
        let cw = char_width_est(ch);
        if used + cw > budget {
            break;
        }
        out.push(ch);
        used += cw;
    }
    while out.ends_with(' ') {
        out.pop();
    }
    if out.is_empty() {
        return String::new();
    }
    out.push('…');
    // Append Right-to-Left Mark so the neutral ellipsis stays at the visual left (truncated end)
    // of RTL SVG `<text>` instead of jumping to the visual start in an LTR SVG context.
    if has_rtl(&out) {
        out.push('\u{200f}');
    }
    out
}

fn svg_box_overlaps(a: [f64; 4], taken: &[[f64; 4]]) -> bool {
    taken
        .iter()
        .any(|b| a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3])
}

fn format_axis_tick(v: f64, unit: ChartUnit, step: f64, is_end: bool, suffix: &str) -> String {
    let val = if unit == ChartUnit::Percent {
        v * 100.0
    } else {
        v
    };
    let shown_step = if unit == ChartUnit::Percent {
        step * 100.0
    } else {
        step
    };
    let base_decimals = if unit == ChartUnit::Count {
        0
    } else {
        (-shown_step.log10() - 1e-9).ceil().max(0.0) as usize
    };
    let step_has_extra_digit = unit != ChartUnit::Count && base_decimals < 6 && {
        let scaled = shown_step * 10f64.powi(base_decimals as i32);
        (scaled - scaled.round()).abs() > 1e-4
    };
    let decimals = if step_has_extra_digit {
        base_decimals + 1
    } else {
        base_decimals
    };
    let clean_v = if val.abs() < shown_step.abs() * 1e-6 {
        0.0
    } else {
        val
    };
    let num = if clean_v == 0.0 && decimals > 6 {
        "0".to_string()
    } else if clean_v.abs() >= 1e6 || (decimals > 6 && clean_v != 0.0) {
        let raw = format!("{clean_v:.3e}");
        if let Some((d, p)) = raw.split_once('e') {
            format!("{}e{p}", d.trim_end_matches('0').trim_end_matches('.'))
        } else {
            raw
        }
    } else if decimals == 0 {
        let sign = if clean_v < 0.0 { "-" } else { "" };
        format!("{sign}{}", fmt_count(clean_v.abs().round() as u64))
    } else {
        let mut s = format!("{clean_v:.decimals$}");
        // Keep quarter-step labels compact (`0.0, 0.25, 0.5, 0.75, 1.0`) while preserving exact
        // quarter values instead of misrounding 0.25 -> 0.2 and 0.75 -> 0.8.
        if step_has_extra_digit && s.ends_with('0') && base_decimals >= 1 {
            s.pop();
        }
        s
    };
    if unit == ChartUnit::Percent && is_end {
        format!("{num} %")
    } else if !suffix.is_empty() && is_end {
        format!("{num} {suffix}")
    } else {
        num
    }
}

struct NiceAxis {
    ticks: Vec<(f64, String)>,
    from: f64,
    to: f64,
}

impl NiceAxis {
    fn around(
        values: &[f64],
        unit: ChartUnit,
        bounds: Option<(f64, f64)>,
        suffix: &str,
        target_ticks: usize,
    ) -> Option<Self> {
        if let Some((a, b)) = bounds
            && unit == ChartUnit::Count
            && drawable(a)
            && drawable(b)
            && b > a
        {
            let span = b - a;
            let intervals = if span <= 4.0 {
                (span.round() as u32).clamp(1, 4)
            } else {
                4
            };
            let mut raw_vals: Vec<f64> = (0..=intervals)
                .map(|i| {
                    if i == 0 {
                        a.round()
                    } else if i == intervals {
                        b.round()
                    } else {
                        (a + span * (f64::from(i) / f64::from(intervals))).round()
                    }
                })
                .collect();
            raw_vals.dedup_by(|x, y| (*x - *y).abs() < 0.5);
            let last_idx = raw_vals.len().saturating_sub(1);
            let ticks = raw_vals
                .into_iter()
                .enumerate()
                .map(|(idx, v)| {
                    let is_end = idx == 0 || idx == last_idx;
                    (v, format_axis_tick(v, unit, 1.0, is_end, suffix))
                })
                .collect();
            return Some(Self {
                ticks,
                from: 0.0,
                to: 0.0,
            });
        }
        let (mut lo, mut hi) = if let Some((a, b)) = bounds {
            if !drawable(a) || !drawable(b) || b <= a {
                return None;
            }
            (a, b)
        } else {
            let finite = values.iter().copied().filter(|v| drawable(*v));
            let (lo, hi) = finite.fold(None, |acc, v| match acc {
                None => Some((v, v)),
                Some((a, b)) => Some((a.min(v), b.max(v))),
            })?;
            let size = lo.abs().max(hi.abs());
            let pad = if hi - lo > (size * 1e-3).max(1e-90) {
                0.0
            } else if unit == ChartUnit::Count || size < 1e-90 {
                (size * 1e-3).max(1.0)
            } else {
                size * 0.1
            };
            let (mut a, mut b) = (lo - pad, hi + pad);
            if unit == ChartUnit::Percent && lo >= 0.0 && hi <= 1.0 {
                a = a.max(0.0);
                b = b.min(1.0);
            }
            (a, b)
        };
        if (hi - lo).abs() < 1e-120 {
            lo -= 1.0;
            hi += 1.0;
        }
        let rough = (hi - lo) / (target_ticks.max(2) as f64);
        let power = 10f64.powf(rough.log10().floor());
        let mut step = [1.0, 2.0, 2.5, 5.0]
            .into_iter()
            .map(|m| m * power)
            .find(|s| *s >= rough * 0.999)
            .unwrap_or(10.0 * power);
        if unit == ChartUnit::Count {
            step = step.max(1.0);
        }
        let (first, last) = if bounds.is_some() {
            ((lo / step).round(), (hi / step).round())
        } else {
            ((lo / step + 1e-6).floor(), (hi / step - 1e-6).ceil())
        };
        let count = ((last - first).max(1.0) as u32).min(12);
        let raw_vals: Vec<f64> = (0..=count).map(|i| (first + f64::from(i)) * step).collect();
        let last_idx = raw_vals.len().saturating_sub(1);
        let ticks = raw_vals
            .into_iter()
            .enumerate()
            .map(|(idx, v)| {
                let is_end = idx == 0 || idx == last_idx;
                (v, format_axis_tick(v, unit, step, is_end, suffix))
            })
            .collect();
        Some(Self {
            ticks,
            from: 0.0,
            to: 0.0,
        })
    }

    fn at(&self, v: f64) -> f64 {
        let lo = self.ticks[0].0;
        let hi = self.ticks[self.ticks.len() - 1].0;
        let span = hi - lo;
        if span.abs() < 1e-120 {
            return self.from;
        }
        self.from + ((v - lo) / span).clamp(0.0, 1.0) * (self.to - self.from)
    }
}

/// One series in a [`LineChart`].
#[derive(Debug, Clone)]
pub struct LineSeries {
    pub name: String,
    pub points: Vec<(f64, f64)>,
    /// True draws blue (`--new`); false draws grey (`--base`).
    pub highlight: bool,
    /// True draws a dashed line (`bound-new` or `ref-line`).
    pub dashed: bool,
    /// Draw circular dots at each plotted point.
    pub show_dots: bool,
}

/// Configuration for a two-colour line / small-multiple SVG chart.
#[derive(Debug, Clone)]
pub struct LineChart {
    pub x_title: String,
    pub y_title: String,
    pub x_unit: ChartUnit,
    pub y_unit: ChartUnit,
    pub x_bounds: Option<(f64, f64)>,
    pub y_bounds: Option<(f64, f64)>,
    pub series: Vec<LineSeries>,
    /// Optional vertical dashed marker `(x_value, label)` such as the best training step.
    pub v_marker: Option<(f64, String)>,
    /// Optional horizontal dashed reference line `(y_value, label)`.
    pub h_marker: Option<(f64, String)>,
    /// Optional hover tooltips `(x_value, text)`.
    pub tooltips: Vec<(f64, String)>,
    pub width: f64,
    pub height: f64,
    /// Optional top plot margin override (defaults to `26.0` for `y_title` / scatter alignment).
    pub top_pad: Option<f64>,
    pub aria_label: String,
}

impl Default for LineChart {
    fn default() -> Self {
        Self {
            x_title: String::new(),
            y_title: String::new(),
            x_unit: ChartUnit::Count,
            y_unit: ChartUnit::Number,
            x_bounds: None,
            y_bounds: None,
            series: Vec::new(),
            v_marker: None,
            h_marker: None,
            tooltips: Vec::new(),
            width: 460.0,
            height: 222.0,
            top_pad: None,
            aria_label: String::new(),
        }
    }
}

/// Renders a two-colour inline SVG line chart, or `None` when no finite points can be drawn.
pub fn line_chart(chart: &LineChart) -> Option<String> {
    let drawn: Vec<(f64, f64)> = chart
        .series
        .iter()
        .flat_map(|s| s.points.iter().copied())
        .filter(|(x, y)| drawable(*x) && drawable(*y))
        .collect();
    if drawn.is_empty() {
        return None;
    }
    let mut xs: Vec<f64> = drawn.iter().map(|p| p.0).collect();
    let mut ys: Vec<f64> = drawn.iter().map(|p| p.1).collect();
    if let Some((vx, _)) = &chart.v_marker
        && drawable(*vx)
    {
        xs.push(*vx);
    }
    if let Some((hy, _)) = &chart.h_marker
        && drawable(*hy)
    {
        ys.push(*hy);
    }

    let mut y_axis = NiceAxis::around(&ys, chart.y_unit, chart.y_bounds, "", 4)?;
    let mut x_axis = NiceAxis::around(&xs, chart.x_unit, chart.x_bounds, "", 4)?;

    let width = if chart.width.is_finite() {
        chart.width.clamp(280.0, 520.0)
    } else {
        460.0
    };
    let height = if chart.height.is_finite() {
        chart.height.clamp(160.0, 320.0)
    } else {
        222.0
    };
    let top = chart
        .top_pad
        .filter(|v| v.is_finite())
        .map_or(26.0, |v| v.clamp(10.0, 40.0));
    let bottom = height - 46.0;
    let max_y_lbl = y_axis
        .ticks
        .iter()
        .map(|(_, l)| text_width_est(l) + 16.0)
        .fold(48.0, f64::max);
    let left = max_y_lbl.min(width * 0.36);
    let max_name = chart
        .series
        .iter()
        .filter(|s| s.points.iter().any(|(x, y)| drawable(*x) && drawable(*y)))
        .map(|s| text_width_est(&clean(&s.name)))
        .fold(0.0, f64::max);
    let right_pad = if max_name > 0.0 {
        (max_name + 38.0).min(width * 0.40)
    } else {
        16.0
    };
    let right = (width - right_pad).max(left + 80.0);

    x_axis.from = left;
    x_axis.to = right;
    y_axis.from = bottom;
    y_axis.to = top;

    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 {width:.0} {height:.0}\" role=\"img\" aria-label=\"{}\">\n",
        escape(&chart.aria_label)
    );
    let mut taken: Vec<[f64; 4]> = Vec::new();
    let push_text =
        |dst: &mut String, taken: &mut Vec<[f64; 4]>, x: f64, y: f64, cls: &str, txt: &str| {
            let cleaned = clean(txt);
            if cleaned.is_empty() {
                return;
            }
            let w = text_width_est(&cleaned);
            let anchor = if cls.split(' ').any(|c| c == "e") {
                x - w
            } else if cls.split(' ').any(|c| c == "m") {
                x - w / 2.0
            } else {
                x
            };
            taken.push([anchor - 2.0, y - 10.0, anchor + w + 2.0, y + 2.0]);
            let cls_attr = if cls.is_empty() {
                String::new()
            } else {
                format!(" class=\"{cls}\"")
            };
            let _ = writeln!(
                dst,
                "<text x=\"{x:.1}\" y=\"{y:.1}\" font-size=\"12\"{cls_attr}>{}</text>",
                escape(&cleaned)
            );
        };

    // Gridlines & Y ticks (fitted so wide ticks never clip past x = 0)
    for (idx, (v, label)) in y_axis.ticks.iter().enumerate() {
        let py = y_axis.at(*v);
        let line_cls = if idx == 0 { "axis-line" } else { "grid-line" };
        let _ = writeln!(
            out,
            "<line x1=\"{left:.1}\" y1=\"{py:.1}\" x2=\"{right:.1}\" y2=\"{py:.1}\" class=\"{line_cls}\"/>"
        );
        let fitted = fit_svg_text(label, left - 10.0);
        push_text(&mut out, &mut taken, left - 8.0, py + 4.0, "e", &fitted);
    }

    // X ticks (guarantee zero overlap even with wide scientific-notation ticks)
    let x_count = x_axis.ticks.len();
    let last_lbl = x_axis
        .ticks
        .last()
        .map(|(_, l)| fit_svg_text(l, (right - left) * 0.45))
        .unwrap_or_default();
    let last_x = (right + 4.0).min(width - 4.0);
    let last_tick_left = last_x - text_width_est(&last_lbl);
    let mut last_x_end = -1e9_f64;
    for (idx, (v, label)) in x_axis.ticks.iter().enumerate() {
        let px = x_axis.at(*v);
        let fitted = fit_svg_text(label, (right - left) * 0.45);
        let w = text_width_est(&fitted);
        let (tx, cls, lx, rx) = if idx == 0 {
            (px, "", px, px + w)
        } else if idx + 1 == x_count {
            let ex = (px + 4.0).min(width - 4.0);
            (ex, "e", ex - w, ex)
        } else {
            (px, "m", px - w / 2.0, px + w / 2.0)
        };
        let fits = if idx == 0 {
            rx <= right
        } else if idx + 1 == x_count {
            lx >= left && lx > last_x_end + 8.0
        } else {
            lx > last_x_end + 10.0 && rx < last_tick_left - 10.0
        };
        if fits {
            push_text(&mut out, &mut taken, tx, bottom + 18.0, cls, &fitted);
            last_x_end = rx;
        }
    }

    // Axis titles (bounded strictly inside viewBox)
    if !chart.y_title.is_empty() {
        let fitted = fit_svg_text(&chart.y_title, width - left - 4.0);
        push_text(&mut out, &mut taken, left, top - 11.0, "", &fitted);
    }
    if !chart.x_title.is_empty() {
        let mid = (left + right) / 2.0;
        let max_w = 2.0 * mid.min(width - mid) - 8.0;
        let fitted = fit_svg_text(&chart.x_title, max_w);
        push_text(&mut out, &mut taken, mid, bottom + 38.0, "m", &fitted);
    }

    // Optional horizontal marker
    if let Some((hy, label)) = &chart.h_marker
        && drawable(*hy)
    {
        let py = y_axis.at(*hy);
        let _ = writeln!(
            out,
            "<line x1=\"{left:.1}\" y1=\"{py:.1}\" x2=\"{right:.1}\" y2=\"{py:.1}\" class=\"ref-line\"/>"
        );
        let fitted = fit_svg_text(label, right - left - 8.0);
        if !fitted.is_empty() {
            let w = text_width_est(&fitted);
            let candidates = [py - 6.0, py + 14.0];
            for ly in candidates {
                if ly < top + 10.0 || ly > bottom - 2.0 {
                    continue;
                }
                let area = [right - 4.0 - w - 2.0, ly - 10.0, right - 2.0, ly + 2.0];
                if !svg_box_overlaps(area, &taken) {
                    push_text(&mut out, &mut taken, right - 4.0, ly, "e", &fitted);
                    break;
                }
            }
        }
    }

    // Optional vertical marker (e.g. best step)
    if let Some((vx, _)) = &chart.v_marker
        && drawable(*vx)
    {
        let px = x_axis.at(*vx);
        let _ = writeln!(
            out,
            "<line x1=\"{px:.1}\" y1=\"{top:.1}\" x2=\"{px:.1}\" y2=\"{bottom:.1}\" class=\"ref-line\"/>"
        );
    }

    // Plot series (base grey first, then blue highlight on top)
    let mut ends: Vec<(f64, f64, &str, bool, &'static str)> = Vec::new();
    let ordered: Vec<&LineSeries> = chart
        .series
        .iter()
        .filter(|s| !s.highlight)
        .chain(chart.series.iter().filter(|s| s.highlight))
        .collect();
    for s in ordered {
        let thinned = thin_points(&s.points);
        let line_cls = match (s.highlight, s.dashed) {
            (true, false) => "series-new",
            (true, true) => "bound-new",
            (false, false) => "series-base",
            (false, true) => "ref-line",
        };
        let dot_cls = if s.highlight { "dot-new" } else { "dot-base" };
        let mut path = String::new();
        let mut dots: Vec<(f64, f64)> = Vec::new();
        let mut last_valid: Option<(f64, f64)> = None;
        for part in thinned.split(|(x, y)| !drawable(*x) || !drawable(*y)) {
            if part.is_empty() {
                continue;
            }
            let mapped: Vec<(f64, f64)> = part
                .iter()
                .map(|(x, y)| (x_axis.at(*x), y_axis.at(*y)))
                .collect();
            for (i, (px, py)) in mapped.iter().enumerate() {
                let cmd = if i == 0 { 'M' } else { 'L' };
                let _ = write!(path, "{cmd}{px:.1} {py:.1}");
            }
            if s.show_dots || (!s.dashed && (mapped.len() == 1 || thinned.len() <= 24)) {
                dots.extend(&mapped);
            }
            last_valid = mapped.last().copied();
        }
        if !path.is_empty() {
            let _ = writeln!(out, "<path class=\"{line_cls}\" d=\"{path}\"/>");
        }
        for (px, py) in dots {
            let _ = writeln!(
                out,
                "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"3.5\" class=\"{dot_cls}\"/>"
            );
        }
        if let Some((ex, ey)) = last_valid
            && !s.name.is_empty()
        {
            ends.push((ex, ey, &s.name, s.highlight, line_cls));
        }
    }

    // Right-margin non-overlapping series labels with matching line swatches (dashed for dashed
    // reference series, solid for curves) spaced cleanly past x = right so plotted dots never collide.
    ends.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut above = top - 6.0;
    let label_x = right + 28.0;
    let swatch_x0 = right + 12.0;
    let swatch_x1 = right + 24.0;
    let max_label_w = (width - label_x - 2.0).max(0.0);
    for (i, (_ex, ey, name, highlight, line_cls)) in ends.iter().enumerate() {
        let lowest = bottom - 15.0 * (ends.len() - 1 - i) as f64;
        let ly = ey.max(above + 15.0).min(lowest).max(top + 8.0);
        above = ly;
        let _ = writeln!(
            out,
            "<line x1=\"{swatch_x0:.1}\" y1=\"{ly:.1}\" x2=\"{swatch_x1:.1}\" y2=\"{ly:.1}\" class=\"{line_cls}\"><title>{}</title></line>",
            escape(name)
        );
        let text_cls = if *highlight { "lbl-ink" } else { "" };
        let fitted = fit_svg_text(name, max_label_w);
        push_text(&mut out, &mut taken, label_x, ly + 4.0, text_cls, &fitted);
    }

    // Vertical marker label placed at the first collision-free slot inside the plot
    if let Some((vx, label)) = &chart.v_marker
        && drawable(*vx)
        && !label.is_empty()
    {
        let px = x_axis.at(*vx);
        let side_room = (right - px - 8.0).max(px - left - 8.0).max(0.0);
        let fitted = fit_svg_text(label, side_room);
        if !fitted.is_empty() {
            let w = text_width_est(&fitted);
            let mut chosen = None;
            for step in 1..=16 {
                let y = top + 10.0 + (bottom - top - 16.0) * (step as f64 / 17.0);
                for (tx, cls, lx, rx) in [
                    (px + 6.0, "", px + 6.0, px + 6.0 + w),
                    (px - 6.0, "e", px - 6.0 - w, px - 6.0),
                ] {
                    if lx < left || rx > right {
                        continue;
                    }
                    let area = [lx - 2.0, y - 10.0, rx + 2.0, y + 2.0];
                    if !svg_box_overlaps(area, &taken) {
                        chosen = Some((tx, y, cls));
                        break;
                    }
                }
                if chosen.is_some() {
                    break;
                }
            }
            if let Some((tx, ty, cls)) = chosen {
                push_text(&mut out, &mut taken, tx, ty, cls, &fitted);
            }
        }
    }

    // Optional hover tooltip strips
    if !chart.tooltips.is_empty() {
        let valid: Vec<(f64, &str)> = chart
            .tooltips
            .iter()
            .filter(|(x, _)| drawable(*x))
            .map(|(x, t)| (x_axis.at(*x), t.as_str()))
            .collect();
        if !valid.is_empty() {
            let mut edges = vec![left];
            edges.extend(valid.windows(2).map(|w| (w[0].0 + w[1].0) / 2.0));
            edges.push(right);
            for ((_, tip), edge) in valid.iter().zip(edges.windows(2)) {
                let w = edge[1] - edge[0];
                if w > 0.5 {
                    let _ = writeln!(
                        out,
                        "<rect class=\"hover-band\" x=\"{:.1}\" y=\"{top:.1}\" width=\"{w:.1}\" \
                         height=\"{:.1}\"><title>{}</title></rect>",
                        edge[0],
                        bottom - top,
                        escape(tip)
                    );
                }
            }
        }
    }

    out.push_str("</svg>");
    Some(out)
}

/// Visual marker style for a point in [`ScatterChart`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PointStyle {
    /// Selected / winning candidate (solid blue dot).
    New,
    /// Unselected candidate (solid grey dot).
    BaseDot,
    /// Baseline / stock model (hollow grey ring).
    BaseRing,
}

/// One labelled point in a [`ScatterChart`].
#[derive(Debug, Clone)]
pub struct ScatterPoint {
    pub label: String,
    pub x: f64,
    pub y: f64,
    pub style: PointStyle,
}

/// Scatter / Pareto frontier SVG chart (e.g. `climb board` accuracy vs p95 latency).
#[derive(Debug, Clone)]
pub struct ScatterChart {
    pub x_title: String,
    pub y_title: String,
    pub x_unit: ChartUnit,
    pub y_unit: ChartUnit,
    pub x_suffix: String,
    pub y_bounds: Option<(f64, f64)>,
    pub points: Vec<ScatterPoint>,
    /// Ordered points along the Pareto frontier drawn as a dashed blue polyline.
    pub pareto_frontier: Vec<(f64, f64)>,
    pub aria_label: String,
}

/// Renders a two-colour scatter / Pareto frontier SVG chart, or `None` if no finite points exist.
pub fn scatter_chart(chart: &ScatterChart) -> Option<String> {
    let valid: Vec<&ScatterPoint> = chart
        .points
        .iter()
        .filter(|p| drawable(p.x) && drawable(p.y))
        .collect();
    if valid.is_empty() {
        return None;
    }
    let xs: Vec<f64> = valid.iter().map(|p| p.x).chain([0.0]).collect();
    let ys: Vec<f64> = valid.iter().map(|p| p.y).collect();
    let suffix = fit_svg_text(&chart.x_suffix, 48.0);
    let mut x_axis = NiceAxis::around(&xs, chart.x_unit, None, &suffix, 4)?;
    let mut y_axis = NiceAxis::around(&ys, chart.y_unit, chart.y_bounds, "", 4)?;

    let (width, height, right, bottom, top) = (400.0, 222.0, 384.0, 176.0, 26.0);
    let max_y_lbl = y_axis
        .ticks
        .iter()
        .map(|(_, l)| text_width_est(l) + 16.0)
        .fold(52.0, f64::max);
    let left = max_y_lbl.min(width * 0.36);
    x_axis.from = left;
    x_axis.to = right;
    y_axis.from = bottom;
    y_axis.to = top;

    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 {width:.0} {height:.0}\" role=\"img\" aria-label=\"{}\">\n",
        escape(&chart.aria_label)
    );
    let mut taken: Vec<[f64; 4]> = Vec::new();
    let push_text = |dst: &mut String,
                     taken: &mut Vec<[f64; 4]>,
                     x: f64,
                     y: f64,
                     anchor: &str,
                     cls: &str,
                     txt: &str| {
        let cleaned = clean(txt);
        if cleaned.is_empty() {
            return;
        }
        let w = text_width_est(&cleaned);
        let lx = match anchor {
            "end" => x - w,
            "middle" => x - w / 2.0,
            _ => x,
        };
        taken.push([lx - 2.0, y - 10.0, lx + w + 2.0, y + 2.0]);
        let cls_attr = if cls.is_empty() {
            String::new()
        } else {
            format!(" class=\"{cls}\"")
        };
        let _ = writeln!(
            dst,
            "<text x=\"{x:.1}\" y=\"{y:.1}\" font-size=\"12\" text-anchor=\"{anchor}\"{cls_attr}>{}</text>",
            escape(&cleaned)
        );
    };

    // Gridlines & Y ticks (dynamic left margin + bounded text)
    for (idx, (v, lbl)) in y_axis.ticks.iter().enumerate() {
        let py = y_axis.at(*v);
        let cls = if idx == 0 { "axis-line" } else { "grid-line" };
        let _ = writeln!(
            out,
            "<line x1=\"{left:.1}\" y1=\"{py:.1}\" x2=\"{right:.1}\" y2=\"{py:.1}\" class=\"{cls}\"/>"
        );
        let fitted = fit_svg_text(lbl, left - 10.0);
        push_text(
            &mut out,
            &mut taken,
            left - 8.0,
            py + 4.0,
            "end",
            "",
            &fitted,
        );
    }

    // X ticks (skip overlapping intermediate ticks when wide/suffixed)
    let xn = x_axis.ticks.len();
    let last_lbl = x_axis
        .ticks
        .last()
        .map(|(_, l)| fit_svg_text(l, (right - left) * 0.45))
        .unwrap_or_default();
    let last_tick_left = right - text_width_est(&last_lbl);
    let mut last_x_end = -1e9_f64;
    for (idx, (v, lbl)) in x_axis.ticks.iter().enumerate() {
        let px = x_axis.at(*v);
        let fitted = fit_svg_text(lbl, (right - left) * 0.45);
        let w = text_width_est(&fitted);
        let (anchor, lx, rx) = if idx == 0 {
            ("start", px, px + w)
        } else if idx + 1 == xn {
            ("end", px - w, px)
        } else {
            ("middle", px - w / 2.0, px + w / 2.0)
        };
        let fits = if idx == 0 {
            rx <= right
        } else if idx + 1 == xn {
            lx >= left && lx > last_x_end + 8.0
        } else {
            lx > last_x_end + 10.0 && rx < last_tick_left - 10.0
        };
        if fits {
            push_text(&mut out, &mut taken, px, bottom + 20.0, anchor, "", &fitted);
            last_x_end = rx;
        }
    }

    // Y and X axis titles (bounded strictly inside viewBox)
    if !chart.y_title.is_empty() {
        let fitted = fit_svg_text(&chart.y_title, width - left - 4.0);
        push_text(&mut out, &mut taken, left, top - 11.0, "start", "", &fitted);
    }
    if !chart.x_title.is_empty() {
        let mid = (left + right) / 2.0;
        let max_w = 2.0 * mid.min(width - mid) - 8.0;
        let fitted = fit_svg_text(&chart.x_title, max_w);
        push_text(
            &mut out,
            &mut taken,
            mid,
            height - 6.0,
            "middle",
            "",
            &fitted,
        );
    }

    let frontier: Vec<(f64, f64)> = chart
        .pareto_frontier
        .iter()
        .copied()
        .filter(|(x, y)| drawable(*x) && drawable(*y))
        .collect();
    let frontier_px: Vec<(f64, f64)> = frontier
        .iter()
        .map(|(x, y)| (x_axis.at(*x), y_axis.at(*y)))
        .collect();
    if frontier_px.len() >= 2 {
        let pts: Vec<String> = frontier_px
            .iter()
            .map(|(px, py)| format!("{px:.1},{py:.1}"))
            .collect();
        let _ = writeln!(
            out,
            "<polyline class=\"pareto-line\" points=\"{}\"/>",
            pts.join(" ")
        );
    }

    // Paint grey/context dots first, then blue selected/winning dots LAST so blue always sits on top.
    let point_meta = |p: &&ScatterPoint| {
        let (px, py) = (x_axis.at(p.x), y_axis.at(p.y));
        let (cls, r, lbl_cls) = match p.style {
            PointStyle::New => ("dot-new", 5.5, "lbl-ink"),
            PointStyle::BaseDot => ("dot-base", 4.5, ""),
            PointStyle::BaseRing => ("ring-base", 5.0, ""),
        };
        (px, py, cls, r, lbl_cls)
    };
    let mut dot_boxes: Vec<[f64; 4]> = Vec::with_capacity(valid.len());
    for p in valid
        .iter()
        .filter(|p| p.style != PointStyle::New)
        .chain(valid.iter().filter(|p| p.style == PointStyle::New))
    {
        let (px, py, cls, r, _) = point_meta(p);
        dot_boxes.push([px - r - 2.0, py - r - 2.0, px + r + 2.0, py + r + 2.0]);
        let _ = writeln!(
            out,
            "<circle cx=\"{px:.1}\" cy=\"{py:.1}\" r=\"{r:.1}\" class=\"{cls}\"><title>{}</title></circle>",
            escape(&p.label)
        );
    }

    // Keep dot bounding boxes separate from text-label boxes so labels clear every dot by >=2 px
    // AND clear every other text label vertically by >=4.5 px (preventing descender/cap collision).
    let mut text_taken: Vec<[f64; 4]> = taken.clone();
    let hits_frontier = |area: [f64; 4]| -> bool {
        frontier_px.windows(2).any(|seg| {
            let ((x1, y1), (x2, y2)) = (seg[0], seg[1]);
            (0..=16).any(|k| {
                let t = f64::from(k) / 16.0;
                let x = x1 + (x2 - x1) * t;
                let y = y1 + (y2 - y1) * t;
                x >= area[0] - 2.0 && x <= area[2] + 2.0 && y >= area[1] - 2.0 && y <= area[3] + 2.0
            })
        })
    };

    // Place labels in priority order: winning blue dot, baseline ring, then context dots.
    let base_max_px = ((right - left) * 0.44).min(140.0);
    for p in valid
        .iter()
        .filter(|p| p.style == PointStyle::New)
        .chain(valid.iter().filter(|p| p.style == PointStyle::BaseRing))
        .chain(valid.iter().filter(|p| p.style == PointStyle::BaseDot))
    {
        let (px, py, _, r, lbl_cls) = point_meta(p);
        let try_place = |max_px: f64| -> Option<(f64, f64, &'static str, [f64; 4], String)> {
            let fitted = fit_svg_text(&p.label, max_px);
            if fitted.is_empty() {
                return None;
            }
            let w = text_width_est(&fitted);
            let candidates = [
                (px, py - r - 6.0, "middle", px - w / 2.0, px + w / 2.0),
                (
                    px - r - 6.0,
                    py + 4.0,
                    "end",
                    px - r - 6.0 - w,
                    px - r - 6.0,
                ),
                (
                    px + r + 6.0,
                    py + 4.0,
                    "start",
                    px + r + 6.0,
                    px + r + 6.0 + w,
                ),
                (
                    px + r + 6.0,
                    py - 3.5,
                    "start",
                    px + r + 6.0,
                    px + r + 6.0 + w,
                ),
                (
                    px - r - 6.0,
                    py - 3.5,
                    "end",
                    px - r - 6.0 - w,
                    px - r - 6.0,
                ),
                (px, py + r + 15.0, "middle", px - w / 2.0, px + w / 2.0),
                (
                    px - r - 6.0,
                    py - r - 4.0,
                    "end",
                    px - r - 6.0 - w,
                    px - r - 6.0,
                ),
                (
                    px + r + 6.0,
                    py - r - 4.0,
                    "start",
                    px + r + 6.0,
                    px + r + 6.0 + w,
                ),
                (
                    px - r - 6.0,
                    py + r + 14.0,
                    "end",
                    px - r - 6.0 - w,
                    px - r - 6.0,
                ),
                (
                    px + r + 6.0,
                    py + r + 14.0,
                    "start",
                    px + r + 6.0,
                    px + r + 6.0 + w,
                ),
            ];
            let valid_slot = |&(tx, ty, anchor, lx, rx): &(f64, f64, &'static str, f64, f64)| {
                if lx < left || rx > width - 2.0 || ty < top + 10.0 || ty > bottom - 2.0 {
                    return None;
                }
                let dot_area = [lx - 2.0, ty - 10.0, rx + 2.0, ty + 2.0];
                let lbl_area = [lx - 3.0, ty - 12.0, rx + 3.0, ty + 4.5];
                (!svg_box_overlaps(dot_area, &dot_boxes)
                    && !svg_box_overlaps(lbl_area, &text_taken))
                .then_some((tx, ty, anchor, dot_area, lbl_area))
            };
            candidates
                .iter()
                .filter_map(valid_slot)
                .find(|&(_, _, _, dot_area, _)| !hits_frontier(dot_area))
                .or_else(|| candidates.iter().filter_map(valid_slot).next())
                .map(|(tx, ty, anchor, _, lbl_area)| (tx, ty, anchor, lbl_area, fitted))
        };
        if let Some((tx, ty, anchor, lbl_area, fitted)) =
            try_place(base_max_px).or_else(|| try_place(96.0))
        {
            push_text(&mut out, &mut taken, tx, ty, anchor, lbl_cls, &fitted);
            text_taken.push(lbl_area);
        }
    }
    out.push_str("</svg>");
    Some(out)
}

/// One confidence bin for [`reliability_chart`].
#[derive(Debug, Clone)]
pub struct ReliabilityBinPoint {
    pub low: f64,
    pub high: f64,
    pub count: usize,
    pub mean_confidence: Option<f64>,
    pub accuracy: Option<f64>,
}

/// Renders the calibration reliability diagram with count bars underneath (`viewBox="0 0 460 230"`).
///
/// The `0 %`–`100 %` accuracy band uses `(top=14, bottom=173)` so all five horizontal gridlines
/// align pixel-for-pixel beside a paired [`selective_accuracy_chart`] (`viewBox="0 0 460 198"`),
/// with the bin-count strip extending cleanly below `0 %`.
pub fn reliability_chart(bins: &[ReliabilityBinPoint]) -> String {
    let filled: Vec<(&ReliabilityBinPoint, f64, f64)> = bins
        .iter()
        .filter_map(|b| {
            let conf = b.mean_confidence.filter(|v| v.is_finite())?;
            let acc = b.accuracy.filter(|v| v.is_finite())?;
            (b.count > 0).then_some((b, conf.clamp(0.0, 1.0), acc.clamp(0.0, 1.0)))
        })
        .collect();
    let max_count = filled
        .iter()
        .map(|(b, _, _)| b.count)
        .max()
        .unwrap_or(1)
        .max(1);
    let aria = if let Some((_, conf, acc)) = filled.last() {
        format!(
            "Confidence against truth across {} bins: highest populated bin has {} answers at {} confidence and {} accuracy.",
            filled.len(),
            filled.last().map_or(0, |(b, _, _)| b.count),
            fmt_pct(*conf),
            fmt_pct(*acc)
        )
    } else {
        "Confidence against truth calibration diagram with no populated bins.".to_string()
    };
    let (left, right, top, bottom) = (48.0, 444.0, 14.0, 173.0);
    let to_x = |v: f64| left + v.clamp(0.0, 1.0) * (right - left);
    let to_y = |v: f64| bottom - v.clamp(0.0, 1.0) * (bottom - top);

    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 460 230\" role=\"img\" aria-label=\"{}\">\n",
        escape(&aria)
    );
    for (i, lbl) in ["0 %", "25", "50", "75", "100 %"].iter().enumerate() {
        let py = to_y(i as f64 * 0.25);
        let cls = if i == 0 { "axis-line" } else { "grid-line" };
        let _ = writeln!(
            out,
            "<line x1=\"{left}\" y1=\"{py:.1}\" x2=\"{right}\" y2=\"{py:.1}\" class=\"{cls}\"/>"
        );
        let _ = writeln!(
            out,
            "<text x=\"40\" y=\"{:.1}\" font-size=\"13\" text-anchor=\"end\">{lbl}</text>",
            py + 4.0
        );
    }
    let _ = writeln!(
        out,
        "<line x1=\"{left}\" y1=\"{bottom}\" x2=\"{right}\" y2=\"{top}\" class=\"ref-line\"/>"
    );
    for (_, conf, acc) in &filled {
        let cx = to_x(*conf);
        let _ = writeln!(
            out,
            "<line x1=\"{cx:.1}\" y1=\"{:.1}\" x2=\"{cx:.1}\" y2=\"{:.1}\" class=\"series-new\"/>",
            to_y(*conf),
            to_y(*acc)
        );
    }
    for (bin, conf, acc) in &filled {
        let tip = format!(
            "{} answers: confidence {}, accuracy {}",
            fmt_count(bin.count as u64),
            fmt_pct(*conf),
            fmt_pct(*acc)
        );
        let _ = writeln!(
            out,
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4\" class=\"dot-new\"><title>{}</title></circle>",
            to_x(*conf),
            to_y(*acc),
            escape(&tip)
        );
    }

    // Count bar strip below the 0 % axis line
    let count_base = 205.0_f64;
    out.push_str("<text x=\"40\" y=\"202\" font-size=\"12\" text-anchor=\"end\">count</text>\n");
    let _ = writeln!(
        out,
        "<line x1=\"{left}\" y1=\"{count_base:.0}\" x2=\"{right}\" y2=\"{count_base:.0}\" class=\"axis-line\"/>"
    );
    for (bin, conf, _) in &filled {
        let (lo, hi) = if bin.low.is_finite() && bin.high.is_finite() {
            (
                bin.low.min(bin.high).clamp(0.0, 1.0),
                bin.low.max(bin.high).clamp(0.0, 1.0),
            )
        } else {
            (
                (*conf - 0.05).clamp(0.0, 1.0),
                (*conf + 0.05).clamp(0.0, 1.0),
            )
        };
        let mid = ((lo + hi) * 0.5).clamp(0.0, 1.0);
        let bw = (((hi - lo).max(0.04) * (right - left)) - 8.0).clamp(10.0, 32.0);
        let bx = (to_x(mid) - bw * 0.5).clamp(left, right - bw);
        let bh = (22.0 * bin.count as f64 / max_count as f64).max(2.0);
        let by = count_base - bh;
        let tip = format!(
            "{} answers in {} to {}",
            fmt_count(bin.count as u64),
            fmt_pct(lo),
            fmt_pct(hi)
        );
        let _ = writeln!(
            out,
            "<rect x=\"{bx:.1}\" y=\"{by:.1}\" width=\"{bw:.1}\" height=\"{bh:.1}\" class=\"bar-ctx\"><title>{}</title></rect>",
            escape(&tip)
        );
    }
    for (i, (lbl, anchor)) in [
        ("0 %", "start"),
        ("25", "middle"),
        ("50", "middle"),
        ("75", "middle"),
        ("100 %", "end"),
    ]
    .iter()
    .enumerate()
    {
        let px = to_x(i as f64 * 0.25);
        let _ = writeln!(
            out,
            "<text x=\"{px:.1}\" y=\"223\" font-size=\"13\" text-anchor=\"{anchor}\">{lbl}</text>"
        );
    }
    out.push_str("</svg>");
    out
}

/// One point on a selective accuracy-coverage curve (`eval` or `defer fit`).
#[derive(Debug, Clone)]
pub struct CoveragePoint {
    pub coverage: f64,
    pub accuracy: f64,
    /// Optional 95 % certified lower bound (for `defer fit`).
    pub lower_bound: Option<f64>,
    pub min_probability: Option<f64>,
    pub count: usize,
    /// Highlights this point with a double-ring halo (`chosen` operating point).
    pub chosen: bool,
}

/// Renders a selective accuracy-coverage curve (`viewBox="0 0 460 198"`).
///
/// Works for both `eval` (`y_min = 0.0`, `promise = None`, dashed `all kept` line) and
/// `defer fit` (`y_min = 0.5`, `promise = Some(0.8)`, dashed certified lower bound + chosen halo).
pub fn selective_accuracy_chart(
    points: &[CoveragePoint],
    promise: Option<f64>,
    y_min: f64,
    aria_label: &str,
) -> String {
    selective_accuracy_chart_titled(points, promise, y_min, "", aria_label)
}

/// Renders a selective accuracy-coverage curve with an optional X-axis title.
///
/// When `x_title` is non-empty, uses `viewBox="0 0 460 216"` with plot margins `(top=14, bottom=170)`
/// so it aligns pixel-for-pixel beside a `460×216` [`line_chart`] (`top_pad: Some(14.0)`).
pub fn selective_accuracy_chart_titled(
    points: &[CoveragePoint],
    promise: Option<f64>,
    y_min: f64,
    x_title: &str,
    aria_label: &str,
) -> String {
    let valid: Vec<&CoveragePoint> = points
        .iter()
        .filter(|p| p.coverage.is_finite() && p.accuracy.is_finite())
        .collect();
    let y_lo = if y_min.is_finite() {
        y_min.clamp(0.0, 0.9)
    } else {
        0.0
    };
    let clean_x_title = clean(x_title);
    let has_x_title = !clean_x_title.is_empty();
    let (height, left, right, top, bottom) = if has_x_title {
        (216.0, 48.0, 444.0, 14.0, 170.0)
    } else {
        (198.0, 48.0, 444.0, 14.0, 173.0)
    };
    let to_x = |cov: f64| left + cov.clamp(0.0, 1.0) * (right - left);
    let to_y = |acc: f64| {
        let t = ((acc.clamp(y_lo, 1.0) - y_lo) / (1.0 - y_lo)).clamp(0.0, 1.0);
        bottom - t * (bottom - top)
    };

    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 460 {height:.0}\" role=\"img\" aria-label=\"{}\">\n",
        escape(aria_label)
    );
    let steps = 4usize;
    for i in 0..=steps {
        let frac = i as f64 / steps as f64;
        let val = y_lo + frac * (1.0 - y_lo);
        let py = to_y(val);
        let cls = if i == 0 { "axis-line" } else { "grid-line" };
        let _ = writeln!(
            out,
            "<line x1=\"{left}\" y1=\"{py:.1}\" x2=\"{right}\" y2=\"{py:.1}\" class=\"{cls}\"/>"
        );
        let lbl = if i == 0 || i == steps {
            format!("{:.0} %", val * 100.0)
        } else {
            format!("{:.0}", val * 100.0)
        };
        let _ = writeln!(
            out,
            "<text x=\"40\" y=\"{:.1}\" font-size=\"13\" text-anchor=\"end\">{lbl}</text>",
            py + 4.0
        );
    }

    let acc_coords: Vec<(f64, f64)> = valid
        .iter()
        .map(|p| (to_x(p.coverage), to_y(p.accuracy)))
        .collect();
    let bound_coords: Vec<(f64, f64)> = valid
        .iter()
        .filter_map(|p| {
            let b = p.lower_bound.filter(|v| v.is_finite())?;
            Some((to_x(p.coverage), to_y(b)))
        })
        .collect();
    let ref_hits_data = |area: [f64; 4]| -> bool {
        let dot_hit = acc_coords.iter().any(|&(cx, cy)| {
            cx + 6.5 >= area[0] && cx - 6.5 <= area[2] && cy + 6.5 >= area[1] && cy - 6.5 <= area[3]
        });
        if dot_hit {
            return true;
        }
        let poly_hit = |pts: &[(f64, f64)]| {
            pts.windows(2).any(|seg| {
                let ((x1, y1), (x2, y2)) = (seg[0], seg[1]);
                (0..=16).any(|k| {
                    let t = f64::from(k) / 16.0;
                    let x = x1 + (x2 - x1) * t;
                    let y = y1 + (y2 - y1) * t;
                    x >= area[0] - 2.0
                        && x <= area[2] + 2.0
                        && y >= area[1] - 2.0
                        && y <= area[3] + 2.0
                })
            })
        };
        poly_hit(&acc_coords) || poly_hit(&bound_coords)
    };
    let place_ref_label = |out: &mut String, py: f64, label: &str, prefer_right: bool| {
        let w = text_width_est(label) * (13.0 / 12.0);
        let right_slots = [
            (right - 4.0, py - 6.0, "end", right - 4.0 - w, right - 4.0),
            (right - 4.0, py + 16.0, "end", right - 4.0 - w, right - 4.0),
        ];
        let left_slots = [
            (left + 8.0, py - 6.0, "start", left + 8.0, left + 8.0 + w),
            (left + 8.0, py + 16.0, "start", left + 8.0, left + 8.0 + w),
        ];
        let ordered = if prefer_right {
            [right_slots[0], right_slots[1], left_slots[0], left_slots[1]]
        } else {
            [right_slots[1], right_slots[0], left_slots[1], left_slots[0]]
        };
        for (tx, ty, anchor, lx, rx) in ordered {
            if lx < left + 2.0 || rx > right - 2.0 || ty < top + 11.0 || ty > bottom - 4.0 {
                continue;
            }
            let area = [lx - 2.0, ty - 11.0, rx + 2.0, ty + 2.0];
            if !ref_hits_data(area) {
                let anchor_attr = if anchor == "start" {
                    String::new()
                } else {
                    format!(" text-anchor=\"{anchor}\"")
                };
                let _ = writeln!(
                    out,
                    "<text x=\"{tx:.1}\" y=\"{ty:.1}\" font-size=\"13\"{anchor_attr}>{label}</text>"
                );
                return;
            }
        }
    };

    if let Some(p) = promise.filter(|v| v.is_finite()) {
        let py = to_y(p);
        let _ = writeln!(
            out,
            "<line x1=\"{left}\" y1=\"{py:.1}\" x2=\"{right}\" y2=\"{py:.1}\" class=\"ref-line\"/>"
        );
        place_ref_label(&mut out, py, "promise", false);
    } else if let Some(last) = valid.last() {
        let py = to_y(last.accuracy);
        let _ = writeln!(
            out,
            "<line x1=\"{left}\" y1=\"{py:.1}\" x2=\"{right}\" y2=\"{py:.1}\" class=\"ref-line\"/>"
        );
        place_ref_label(&mut out, py, "all kept", true);
    }

    // Optional certified 95 % lower bound curve
    let bound_pts: Vec<String> = bound_coords
        .iter()
        .map(|(x, y)| format!("{x:.1},{y:.1}"))
        .collect();
    if bound_pts.len() >= 2 {
        let _ = writeln!(
            out,
            "<polyline class=\"bound-new\" points=\"{}\"/>",
            bound_pts.join(" ")
        );
    }

    // Accuracy polyline
    let acc_pts: Vec<String> = acc_coords
        .iter()
        .map(|(x, y)| format!("{x:.1},{y:.1}"))
        .collect();
    if acc_pts.len() >= 2 {
        let _ = writeln!(
            out,
            "<polyline class=\"series-new\" points=\"{}\"/>",
            acc_pts.join(" ")
        );
    }

    for p in &valid {
        let (cx, cy) = (to_x(p.coverage), to_y(p.accuracy));
        let tip = match p.min_probability.filter(|v| v.is_finite()) {
            Some(mp) => format!(
                "{} kept ({}): accuracy {}, min confidence {}",
                fmt_pct(p.coverage),
                fmt_count(p.count as u64),
                fmt_pct(p.accuracy),
                fmt_pct(mp)
            ),
            None => format!(
                "{} kept ({}): accuracy {}",
                fmt_pct(p.coverage),
                fmt_count(p.count as u64),
                fmt_pct(p.accuracy)
            ),
        };
        if p.chosen {
            let _ = writeln!(
                out,
                "<circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"8\" class=\"halo-new\"/>"
            );
        }
        let r = if p.chosen { 4.0 } else { 3.5 };
        let _ = writeln!(
            out,
            "<circle cx=\"{cx:.1}\" cy=\"{cy:.1}\" r=\"{r:.1}\" class=\"dot-new\"><title>{}</title></circle>",
            escape(&tip)
        );
    }

    let tick_y = bottom + 18.0;
    for (i, (lbl, anchor)) in [
        ("0 %", "start"),
        ("25", "middle"),
        ("50", "middle"),
        ("75", "middle"),
        ("100 %", "end"),
    ]
    .iter()
    .enumerate()
    {
        let px = if i == 4 {
            (right + 4.0).min(456.0)
        } else {
            to_x(i as f64 * 0.25)
        };
        let _ = writeln!(
            out,
            "<text x=\"{px:.1}\" y=\"{tick_y:.1}\" font-size=\"13\" text-anchor=\"{anchor}\">{lbl}</text>"
        );
    }
    if has_x_title {
        let mid = (left + right) / 2.0;
        let fitted = fit_svg_text(&clean_x_title, right - left);
        let _ = writeln!(
            out,
            "<text x=\"{mid:.1}\" y=\"{:.1}\" font-size=\"12\" text-anchor=\"middle\">{}</text>",
            bottom + 38.0,
            escape(&fitted)
        );
    }
    out.push_str("</svg>");
    out
}

/// One bin in a [`histogram_chart`].
#[derive(Debug, Clone)]
pub struct HistogramBin {
    pub low: f64,
    pub high: f64,
    pub count: usize,
}

/// Renders a compact horizontal histogram with an optional vertical limit line (`dataset doctor`).
pub fn histogram_chart(
    bins: &[HistogramBin],
    max_x: f64,
    limit_x: Option<(f64, &str)>,
    x_unit_label: &str,
    summary: Option<(&str, &str)>,
    aria_label: &str,
) -> String {
    let domain_max = if drawable(max_x) && max_x > 0.0 {
        max_x
    } else {
        1.0
    };
    let max_count = bins.iter().map(|b| b.count).max().unwrap_or(1).max(1) as f64;
    let (width, left, right, top, bottom) = (460.0, 12.0, 448.0, 16.0, 78.0);
    let to_x = |v: f64| left + (v / domain_max).clamp(0.0, 1.0) * (right - left);

    let mut out = format!(
        "<svg class=\"chart\" viewBox=\"0 0 460 112\" role=\"img\" aria-label=\"{}\">\n",
        escape(aria_label)
    );
    let mut taken: Vec<[f64; 4]> = Vec::new();
    let push_text = |dst: &mut String,
                     taken: &mut Vec<[f64; 4]>,
                     x: f64,
                     y: f64,
                     anchor: &str,
                     cls: &str,
                     txt: &str| {
        let cleaned = clean(txt);
        if cleaned.is_empty() {
            return;
        }
        let w = text_width_est(&cleaned);
        let lx = match anchor {
            "end" => x - w,
            "middle" => x - w / 2.0,
            _ => x,
        };
        taken.push([lx - 2.0, y - 10.0, lx + w + 2.0, y + 2.0]);
        let cls_attr = if cls.is_empty() {
            String::new()
        } else {
            format!(" class=\"{cls}\"")
        };
        let _ = writeln!(
            dst,
            "<text x=\"{x:.1}\" y=\"{y:.1}\" font-size=\"13\" text-anchor=\"{anchor}\"{cls_attr}>{}</text>",
            escape(&cleaned)
        );
    };

    let _ = writeln!(
        out,
        "<line x1=\"{left}\" y1=\"{bottom}\" x2=\"{right}\" y2=\"{bottom}\" class=\"axis-line\"/>"
    );
    for i in 0..=4 {
        let gx = left + (i as f64 / 4.0) * (right - left);
        let _ = writeln!(
            out,
            "<line x1=\"{gx:.1}\" y1=\"{top}\" x2=\"{gx:.1}\" y2=\"{bottom}\" class=\"grid-line\"/>"
        );
    }
    for b in bins {
        if !b.low.is_finite() || !b.high.is_finite() || b.count == 0 {
            continue;
        }
        let x1 = to_x(b.low.min(b.high));
        let x2 = to_x(b.low.max(b.high)).max(x1 + 4.0);
        let h = ((bottom - top - 4.0) * b.count as f64 / max_count).max(2.0);
        let _ = writeln!(
            out,
            "<rect x=\"{x1:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{h:.1}\" class=\"bar-new\"/>",
            bottom - h,
            (x2 - x1).min(right - x1).max(2.0)
        );
    }

    // Place vertical limit line & its label cleanly on whichever side has more room
    if let Some((lx, label)) = limit_x
        && drawable(lx)
    {
        let px = to_x(lx);
        let _ = writeln!(
            out,
            "<line x1=\"{px:.1}\" y1=\"12\" x2=\"{px:.1}\" y2=\"{bottom}\" class=\"ref-line\"/>"
        );
        let mid = (left + right) / 2.0;
        let (tx, anchor, room) = if px < mid {
            (px + 8.0, "start", right - (px + 8.0))
        } else {
            (px - 8.0, "end", (px - 8.0) - left)
        };
        let fitted = fit_svg_text(label, room.min(180.0));
        if !fitted.is_empty() {
            push_text(&mut out, &mut taken, tx, 38.0, anchor, "", &fitted);
        }
    }

    if let Some((lead, sub)) = summary {
        let max_w = (right - 64.0).min(240.0);
        let lead_fit = fit_svg_text(lead, max_w);
        if !lead_fit.is_empty() {
            let w = text_width_est(&lead_fit);
            if !svg_box_overlaps([62.0, 32.0, 66.0 + w, 44.0], &taken) {
                push_text(
                    &mut out, &mut taken, 64.0, 42.0, "start", "lbl-ink", &lead_fit,
                );
            }
        }
        let sub_fit = fit_svg_text(sub, max_w);
        if !sub_fit.is_empty() {
            let w = text_width_est(&sub_fit);
            if !svg_box_overlaps([62.0, 50.0, 66.0 + w, 62.0], &taken) {
                push_text(&mut out, &mut taken, 64.0, 60.0, "start", "", &sub_fit);
            }
        }
    }

    // X ticks formatted without u64 saturation on huge max_x, skipping any colliding middle ticks
    let unit_suffix = fit_svg_text(x_unit_label, 72.0);
    let step = domain_max / 4.0;
    let tick_strings: Vec<String> = (0..=4)
        .map(|i| {
            let v = domain_max * i as f64 / 4.0;
            let raw = format_axis_tick(
                v,
                ChartUnit::Number,
                step,
                i == 4,
                if i == 4 { &unit_suffix } else { "" },
            );
            fit_svg_text(&raw, (right - left) * 0.45)
        })
        .collect();
    let last_tick_left = right - text_width_est(&tick_strings[4]);
    let mut last_x_end = -1e9_f64;
    for (i, txt) in tick_strings.iter().enumerate() {
        let px = left + (i as f64 / 4.0) * (right - left);
        let w = text_width_est(txt);
        let (anchor, lx, rx) = match i {
            0 => ("start", px, px + w),
            4 => ("end", px - w, px),
            _ => ("middle", px - w / 2.0, px + w / 2.0),
        };
        let fits = if i == 0 {
            rx <= width - 2.0
        } else if i == 4 {
            lx >= 2.0 && lx > last_x_end + 8.0
        } else {
            lx > last_x_end + 10.0 && rx < last_tick_left - 10.0
        };
        if fits {
            push_text(&mut out, &mut taken, px, 99.0, anchor, "", txt);
            last_x_end = rx;
        }
    }
    out.push_str("</svg>");
    out
}

/// Wraps an SVG chart in `<figure>` with a plain-language `<figcaption>`.
pub fn figure(svg: &str, caption_lead: &str, caption_rest: &str) -> String {
    let rest = if caption_rest.is_empty() {
        String::new()
    } else {
        format!(" {}", prose(caption_rest))
    };
    format!(
        "<figure>\n{svg}\n<figcaption><strong>{}</strong>{rest}</figcaption>\n</figure>\n",
        prose(caption_lead)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_and_script_sha256_match_standard_vectors() {
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        // Known SHA-256 of empty string in base64.
        assert_eq!(
            script_sha256(""),
            "47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU="
        );
    }

    #[test]
    fn escape_strips_controls_ansi_and_bidi_overrides() {
        let raw = "\x1b[31mred\x1b[0m\u{202e}rtl\0<tag>&\"'\u{fffe}";
        let out = escape(raw);
        assert_eq!(out, "red rtl &lt;tag&gt;&amp;&quot;&#39;\u{fffd}");
        assert!(out.chars().all(|c| !c.is_control()));
    }

    #[test]
    fn ident_inserts_wbr_only_between_alnum_tokens() {
        assert_eq!(
            ident("needs_human_review"),
            "needs_<wbr/>human_<wbr/>review"
        );
        assert_eq!(ident("_leading_"), "_leading_");
        assert_eq!(ident("חיוב_כפול"), "חיוב_<wbr/>כפול");
        assert_eq!(ident("بطاقة_الدفع"), "بطاقة_<wbr/>الدفع");
        // Never inserts <wbr/> after `/` inside an escaped HTML closing tag.
        let escaped_tag = ident("long_prefix_before_closing</script>tag_name");
        assert!(!escaped_tag.contains("/<wbr/>script"));
    }

    #[test]
    fn anchor_id_sanitizes_hostile_parts_deterministically() {
        let a = anchor_id("err", &["dept", "<script>", "javascript:alert(1)"]);
        let b = anchor_id("err", &["dept", "<script>", "javascript:alert(1)"]);
        let c = anchor_id("err", &["dept", "<script>", "javascript:alert(2)"]);
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(
            a.chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
        );
        assert!(a.as_bytes()[0].is_ascii_alphabetic());
    }

    #[test]
    fn prose_binds_units_and_breaks_only_long_tokens() {
        assert_eq!(
            prose("Best: lora_r8_lr3e4. Answers at 30 ms."),
            "Best: lora_r8_lr3e4. Answers at <span class=\"nu\">30 ms</span>."
        );
        assert_eq!(
            prose("billing (78.0 %)"),
            "billing <span class=\"nu\">(78.0 %)</span>"
        );
        let long = prose("lora_multilingual_r16_lr3e4_headtail_4096_classweights_auto_seed42");
        assert!(long.contains("headtail_<wbr/>4096_<wbr/>classweights"));
        let hostile = prose("<script>alert('x')</script> 95.0 %");
        assert!(!hostile.contains("<script"));
        assert!(hostile.contains("<span class=\"nu\">95.0 %</span>"));
        assert_eq!(
            ident_bidi("تصنيف_التذاكر_العربية_لورا_9988aabb5544 · multilingual"),
            "<bdi>تصنيف_<wbr/>التذاكر_<wbr/>العربية_<wbr/>لورا</bdi>_<wbr/>9988aabb5544 · multilingual"
        );
        let rtl_trunc = fit_svg_text("تصنيف_التذاكر_العربية_لورا", 100.0);
        assert!(
            rtl_trunc.ends_with("…\u{200f}"),
            "RTL SVG truncation should append RLM after ellipsis: {rtl_trunc:?}"
        );
    }

    #[test]
    fn metric_glossary_uses_plain_wording_for_macro_f1() {
        let desc = metric_glossary("Macro-F1").unwrap();
        assert_eq!(
            desc,
            "Equal-weight precision-recall score across labels. 1 is perfect."
        );
        assert!(metric_glossary("ECE").unwrap().contains("0 is perfect"));
    }
}
