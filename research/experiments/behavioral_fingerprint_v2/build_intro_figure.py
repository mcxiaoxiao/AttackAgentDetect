#!/usr/bin/env python3
"""Write the editable SVG overview for the evolving-agent manuscript."""
from __future__ import annotations

from pathlib import Path
import subprocess
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/paper/figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#17324f"
BLUE = "#2676bd"
TEAL = "#238b8e"
MUTED = "#62758a"
GRID = "#d8e2ec"
PALE = "#f5f8fb"
LIGHT_BLUE = "#eaf2fa"
LIGHT_TEAL = "#eaf4f2"
WHITE = "#ffffff"

parts = ["""<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="1260" viewBox="0 0 1000 525">
<title>From evolving Agent stacks to observable execution fingerprints</title>
<desc>Contrasts identity and whole-trace baselines with a windowed B/S/T profile and separate mode-review and trace-relation outputs.</desc>
<defs>
  <marker id="arrow-blue" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="%s"/></marker>
  <marker id="arrow-teal" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="%s"/></marker>
</defs>
<rect width="1000" height="525" fill="%s"/>
""" % (BLUE, TEAL, WHITE)]


def rect(x, y, w, h, fill, stroke=GRID, radius=11, width=1.3):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>')


def txt(x, y, value, size=12, color=NAVY, weight="400", family="Arial,Helvetica,sans-serif", anchor="start"):
    parts.append(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}" dominant-baseline="middle">{escape(value)}</text>')


def multiline(x, y, lines, size=11, color=NAVY, line=16, weight="400", family="Arial,Helvetica,sans-serif"):
    for i, line_text in enumerate(lines):
        txt(x, y + i * line, line_text, size, color, weight, family)


def line(x1, y1, x2, y2, color=BLUE, width=2, arrowhead=None):
    marker = f' marker-end="url(#{arrowhead})"' if arrowhead else ""
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"{marker}/>')


# Opening claim and changing ecosystem.
txt(28, 27, "When Agent stacks change, analyze the execution trace—not the vendor name", 20, NAVY, "700")
txt(29, 55, "Codex · Claude Code · other or updated Agents  |  examples only; exact product identification is not the target", 11, MUTED)
txt(29, 83, "WHY COMMON ROUTES STRAIN IN AN OPEN-SET, FAST-CHANGING ENVIRONMENT", 10, MUTED, "700")

# The two baseline families and the assumptions they bring.
rect(28, 97, 455, 70, PALE)
txt(45, 119, "Reference-dependent model / Agent identification", 12, NAVY, "700")
txt(45, 146, "Known labels or probes → named system; unseen versions need new references.", 10, MUTED)
rect(505, 97, 467, 70, PALE)
txt(522, 119, "Whole-trace command counts or lexical similarity", 12, NAVY, "700")
txt(522, 146, "Useful vocabulary signal; one score can hide where transitions and repetition change.", 9.6, MUTED)

txt(29, 194, "OBSERVATION-AWARE FINGERPRINT PATH", 10, TEAL, "700")

# Input event stream.
rect(28, 218, 178, 149, WHITE, BLUE, 11, 1.6)
txt(43, 240, "1  Observed log", 12, NAVY, "700")
txt(43, 268, "time?   event   executable", 8.7, MUTED, "700", "Menlo,Consolas,monospace")
txt(43, 294, "09:01   1   pwd", 9.2, NAVY, "400", "Menlo,Consolas,monospace")
txt(43, 317, "09:03   2   ls", 9.2, NAVY, "400", "Menlo,Consolas,monospace")
txt(43, 340, "  —      3   grep", 9.2, NAVY, "400", "Menlo,Consolas,monospace")
txt(43, 358, "process / terminal events", 8.5, MUTED)

# Preparation and windowing.
rect(235, 218, 144, 149, LIGHT_BLUE, BLUE, 11, 1.4)
txt(249, 240, "2  Prepare", 12, NAVY, "700")
multiline(249, 277, ["sessionize", "normalize events", "map action category", "retain unknowns"], 10.5, NAVY, 19)
txt(249, 354, "model name excluded", 8.2, MUTED)

rect(406, 218, 124, 149, LIGHT_BLUE, BLUE, 11, 1.4)
txt(419, 240, "3  Window", 11.5, NAVY, "700")
multiline(419, 280, ["ordered,", "consecutive", "events"], 11, NAVY, 20)
txt(419, 354, "J follows trace", 8.4, MUTED)

# Intermediate B/S/T profile: rows are observed windows; blocks mark local,
# sequential, and timing evidence when the corresponding fields are available.
rect(557, 218, 156, 149, LIGHT_TEAL, TEAL, 11, 1.6)
txt(571, 240, "4  B/S/T profile", 11.5, NAVY, "700")
x0, y0, ch = 581, 288, 18
block_specs = [
    ("B", ["#d8e7f3", "#a8c9ef", "#4b92bd"]),
    ("S", ["#d7ebe2", "#9fd2b8", "#238a64"]),
    ("T", ["#e5e7e9", "#b9bdc4", "#858a92"]),
]
for block_index, (name, shades) in enumerate(block_specs):
    bx = x0 + block_index * 41
    txt(bx + 12, 274, name, 7.8, MUTED, "700", anchor="middle")
    for i in range(3):
        yy = y0 + i * ch
        if block_index == 0:
            txt(575, yy + 7, f"w{i+1}", 7.6, MUTED, "400", anchor="end")
        for j in range(2):
            parts.append(
                f'<rect x="{bx+j*13}" y="{yy}" width="11.5" height="15.5" '
                f'rx="1.5" fill="{shades[(i+j) % len(shades)]}"/>'
            )
txt(571, 354, "local · sequence · timing", 8.0, MUTED)

# Separate single-trace and pairwise outputs.
rect(762, 218, 210, 87, LIGHT_BLUE, BLUE, 11, 1.4)
txt(778, 240, "A/H review  ·  one trace", 11.5, NAVY, "700")
txt(778, 269, "recorded-mode score + feature cues", 9.3, NAVY)
txt(778, 293, "review signal, not product identity", 8.3, MUTED)

rect(762, 308, 210, 87, LIGHT_TEAL, TEAL, 11, 1.4)
txt(778, 330, "Trace relation  ·  two traces", 10.9, NAVY, "700")
txt(778, 358, "profiles + command evidence → rank", 9.0, NAVY)
txt(778, 382, "task labels; no forced A/H gate", 8.1, MUTED)

# Flow arrows, including the distinct output branches.
line(209, 293, 231, 293, BLUE, 2.0, "arrow-blue")
line(382, 293, 402, 293, BLUE, 2.0, "arrow-blue")
line(533, 293, 553, 293, BLUE, 2.0, "arrow-blue")
line(717, 293, 738, 293, BLUE, 2.0)
line(738, 261, 738, 351, BLUE, 2.0)
line(738, 261, 758, 261, BLUE, 2.0, "arrow-blue")
line(738, 351, 758, 351, TEAL, 2.0, "arrow-teal")

# Explain the central distinction and state the evidence boundary.
rect(28, 422, 944, 66, "#f2f7f6", "#bedbd6", 9, 1.0)
txt(46, 445, "DISTINCTION", 9.5, TEAL, "700")
txt(142, 445, "Fixed feature extraction needs observed execution events, not enrolled Agent/model identities.", 10.0, NAVY)
txt(46, 472, "Learned readouts still need task labels and held-out validation. Current evidence does not establish exact product, controller, operator, or campaign attribution.", 9.0, MUTED)

parts.append("</svg>\n")
target = OUT / "fingerprint-evolving-agent-overview.svg"
target.write_text("\n".join(parts), encoding="utf-8")
preview = OUT / "fingerprint-evolving-agent-overview.png"
subprocess.run(
    ["sips", "-s", "format", "png", str(target), "--out", str(preview)],
    check=True,
    capture_output=True,
    text=True,
)
print(target)
print(preview)
