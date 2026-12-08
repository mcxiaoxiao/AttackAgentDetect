#!/usr/bin/env python3
"""Build the publication-style comparison used as Figure 2."""
from __future__ import annotations

from pathlib import Path
import subprocess
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#202b36"
BLUE = "#315f7d"
MUTED = "#5d6872"
RULE = "#b9c2ca"
PALE = "#f5f7f8"
GREEN = "#28764b"
RUST = "#a65337"
WHITE = "#ffffff"

parts = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="2640" height="1440" viewBox="0 0 1100 600">
<title>Comparison of model identification and behavioral profiling</title>
<desc>Two stacked research routes compare objectives, evidence, outputs, strengths and limitations.</desc>
<defs>
 <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="{BLUE}"/></marker>
</defs>
<rect width="1100" height="600" fill="{WHITE}"/>
''']


def text(x: int, y: int, value: str, size: float = 15, color: str = INK,
         weight: int = 400, anchor: str = "start") -> None:
    parts.append(
        f'<text x="{x}" y="{y}" font-family="Arial,Helvetica,sans-serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}" dominant-baseline="middle">{escape(value)}</text>'
    )


def rect(x: int, y: int, w: int, h: int, fill: str = WHITE,
         stroke: str = RULE, radius: int = 5, width: float = 1.1) -> None:
    parts.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'
    )


def arrow(x1: int, y1: int, x2: int, y2: int) -> None:
    direction = 1 if x2 >= x1 else -1
    base_x = x2 - direction * 8
    parts.append(
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
        f'stroke="{BLUE}" stroke-width="1.8"/>'
    )
    parts.append(
        f'<path d="M{x2},{y2} L{base_x},{y2 - 4} L{base_x},{y2 + 4} Z" '
        f'fill="{BLUE}"/>'
    )


def rule(y: int) -> None:
    parts.append(f'<line x1="40" y1="{y}" x2="1060" y2="{y}" stroke="{RULE}" stroke-width="1"/>')


def route_box(x: int, y: int, w: int, heading: str, body: str) -> None:
    rect(x, y, w, 76, WHITE, RULE, 4, 1.0)
    text(x + 14, y + 25, heading, 15, INK, 700)
    text(x + 14, y + 53, body, 12.8, MUTED)


# Panel A: identity classification uses a labeled reference/probe route.
text(44, 34, "A", 18, BLUE, 700)
text(74, 34, "PRIOR WORK: MODEL IDENTIFICATION", 17, INK, 700)
text(1048, 34, "Trace  ·  LIDAR", 14, MUTED, 400, "end")

route_box(54, 64, 470, "Labeled references or controlled probes", "known model / harness data + target execution trace")
route_box(576, 64, 470, "Model-family identification", "match target within covered model labels")
arrow(530, 102, 566, 102)

text(70, 167, "✓", 19, GREEN, 700)
text(95, 167, "Identifies families within its evaluated label coverage", 15, INK)
text(570, 167, "×", 19, RUST, 700)
text(596, 167, "An unseen family needs a new label and validated references", 15, INK)

rule(203)

# Panel B: fixed, interpretable profile from compatible logs, with distinct readouts.
text(44, 228, "B", 18, BLUE, 700)
text(74, 228, "OUR PROPOSED ROUTE: BEHAVIORAL PROFILING", 17, INK, 700)
text(1048, 228, "AttackAgent Detect", 14, MUTED, 400, "end")

route_box(54, 258, 250, "Execution-event log", "ordered executable events")

# Compact B/S/T profile shown as three observable blocks.
rect(353, 250, 378, 132, PALE, BLUE, 4, 1.3)
text(368, 270, "B/S/T profile", 16, INK, 700)
text(368, 293, "one row per consecutive event window", 14, MUTED)
block_specs = [
    ("B", ["#a8c9ef", "#c4dcf6", "#deebfa"]),
    ("S", ["#9fd2b8", "#bfe3d0", "#ddf0e5"]),
    ("T", ["#b9bdc4", "#d1d4d8", "#e6e8eb"]),
]
for block_index, (name, shades) in enumerate(block_specs):
    block_x = 486 + block_index * 75
    text(block_x + 24, 306, name, 12, MUTED, 700, "middle")
    for row in range(3):
        for col in range(2):
            shade = shades[(row + col) % len(shades)]
            rect(block_x + col * 22, 313 + row * 17, 17, 10, shade, RULE, .4, 1.2)

# Two application-specific readouts.
rect(808, 254, 238, 54, WHITE, RULE, 4, 1.0)
text(822, 273, "Recorded-mode estimation", 15, INK, 700)
text(822, 294, "single-trace Human / Agent score", 13.5, MUTED)
rect(808, 319, 238, 54, WHITE, RULE, 4, 1.0)
text(822, 338, "Trace-relation scoring", 15, INK, 700)
text(822, 359, "pairwise score for a defined relation", 13.5, MUTED)

arrow(310, 320, 343, 320)
arrow(735, 316, 780, 316)
parts.append(f'<line x1="790" y1="280" x2="790" y2="346" stroke="{BLUE}" stroke-width="1.5"/>')
arrow(790, 280, 800, 280)
arrow(790, 346, 800, 346)

text(70, 417, "✓", 19, GREEN, 700)
text(95, 417, "Compatible unseen Agents need no feature-definition change", 15, INK)
text(70, 449, "✓", 19, GREEN, 700)
text(95, 449, "Feature extraction needs no model-name registry", 15, INK)
text(570, 417, "×", 19, RUST, 700)
text(596, 417, "Score transfer across versions needs held-out validation", 15, INK)
text(570, 449, "×", 19, RUST, 700)
text(596, 449, "Mode and trace-relation readouts use observed B/S/T evidence", 15, INK)

rule(478)
text(54, 511, "A target", 14, BLUE, 700)
text(220, 511, "Identify the generating model", 15, INK)
text(54, 537, "B target", 14, BLUE, 700)
text(220, 537, "Characterize recorded mode and score trace relations", 15, INK)
text(54, 563, "Scope", 14, MUTED, 700)
text(220, 563, "Different tasks; check marks describe design properties, not relative accuracy.", 14, MUTED)

parts.append("</svg>\n")

svg = OUT / "fingerprint-related-work-routes.svg"
png = OUT / "fingerprint-related-work-routes.png"
svg.write_text("\n".join(parts), encoding="utf-8")
subprocess.run(
    ["sips", "-s", "format", "png", str(svg), "--out", str(png)],
    check=True,
    capture_output=True,
    text=True,
)
print(svg)
print(png)
