#!/usr/bin/env python3
"""Build Figure 1 as a clean vector diagram and export its paper PNG."""
from __future__ import annotations

from pathlib import Path
import subprocess
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/paper/figures"
OUT.mkdir(parents=True, exist_ok=True)
SVG = OUT / "fingerprint-v3-overview-editable.svg"
PNG = OUT / "fingerprint-v3-overview.png"
EDITABLE_PNG = OUT / "fingerprint-v3-overview-editable.png"

INK = "#06172f"
BLUE = "#1760d5"
GREEN = "#218a64"
WHITE = "#ffffff"
PANEL_SHADES = {
    "B": ("#a8c9ef", "#c4dcf6", "#deebfa"),
    "S": ("#9fd2b8", "#bfe3d0", "#ddf0e5"),
    "T": ("#b9bdc4", "#d1d4d8", "#e6e8eb"),
}
parts = [r'''<svg xmlns="http://www.w3.org/2000/svg" width="2172" height="724" viewBox="0 0 2172 724" role="img" aria-labelledby="title desc">
<title id="title">Observable execution, behavioral fingerprint, and two readouts</title>
<desc id="desc">A process log feeds B, S, and T feature matrices, which support Human or Agent review and trace association.</desc>
<defs>
 <linearGradient id="paper" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffffff"/><stop offset="1" stop-color="#f3f5f8"/></linearGradient>
 <linearGradient id="humanHalf" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2466f2"/><stop offset="1" stop-color="#053cb6"/></linearGradient>
 <linearGradient id="agentHalf" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2b9d7e"/><stop offset="1" stop-color="#0b674f"/></linearGradient>
 <linearGradient id="pill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#092043"/><stop offset="1" stop-color="#00132f"/></linearGradient>
 <filter id="softShadow" x="-20%" y="-20%" width="150%" height="155%"><feDropShadow dx="0" dy="3" stdDeviation="3" flood-color="#06172f" flood-opacity=".20"/></filter>
 <clipPath id="personRobotClip"><rect x="1746" y="214" width="380" height="140" rx="70"/></clipPath>
</defs>
<rect x="0" y="0" width="2172" height="724" fill="#ffffff"/>
''']


def add(s: str) -> None:
    parts.append(s)


def text(x: float, y: float, value: str, size: float, color: str = INK,
         weight: int = 400, family: str = "Arial,Helvetica,sans-serif",
         anchor: str = "start", letter_spacing: float | None = None) -> None:
    spacing = f' letter-spacing="{letter_spacing}"' if letter_spacing is not None else ""
    add(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{spacing}>{escape(value)}</text>')


def lerp(a: tuple[float, float], b: tuple[float, float], t: float) -> tuple[float, float]:
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def point(tl: tuple[float, float], tr: tuple[float, float],
          bl: tuple[float, float], br: tuple[float, float],
          u: float, v: float) -> tuple[float, float]:
    left = lerp(tl, bl, v)
    right = lerp(tr, br, v)
    return lerp(left, right, u)


PANEL_SHAPE = ((760, 190), (1095, 301), (1098, 627), (763, 516))


def offset_panel(dx: float, dy: float) -> tuple[tuple[float, float], ...]:
    return tuple((x + dx, y + dy) for x, y in PANEL_SHAPE)


def panel(name: str, tl: tuple[float, float], tr: tuple[float, float],
          br: tuple[float, float], bl: tuple[float, float],
          shades: tuple[str, str, str], header: str, title_xy: tuple[float, float]) -> None:
    # Flat vector cells use a restrained, ordered tonal ramp without image texture.
    path = f'M{tl[0]} {tl[1]} L{tr[0]} {tr[1]} L{br[0]} {br[1]} L{bl[0]} {bl[1]} Z'
    add(f'<path d="{path}" fill="{shades[2]}" stroke="none" filter="url(#softShadow)"/>')
    htl, htr = lerp(tl, bl, .215), lerp(tr, br, .215)
    add(f'<path d="M{tl[0]} {tl[1]} L{tr[0]} {tr[1]} L{htr[0]} {htr[1]} L{htl[0]} {htl[1]} Z" '
        f'fill="{header}"/>')
    y0, y1 = .215, 1.0
    rows, cols = 5, 5
    # Deliberate cell-by-cell tonal change: darker toward the upper-left,
    # lighter toward the lower-right, with only three clean vector colors.
    for row in range(rows):
        for col in range(cols):
            tone = min(2, int(3 * (.58 * col / (cols - 1) + .42 * row / (rows - 1))))
            u0, u1 = col / cols, (col + 1) / cols
            v0 = y0 + (1 - y0) * row / rows
            v1 = y0 + (1 - y0) * (row + 1) / rows
            corners = [point(tl, tr, bl, br, u0, v0), point(tl, tr, bl, br, u1, v0),
                       point(tl, tr, bl, br, u1, v1), point(tl, tr, bl, br, u0, v1)]
            cell = " ".join(("M" if idx == 0 else "L") + f"{x:.2f} {y:.2f}"
                            for idx, (x, y) in enumerate(corners)) + " Z"
            add(f'<path d="{cell}" fill="{shades[tone]}"/>')
    # Fine white perspective grid lines, with round caps and one pass only.
    for col in range(1, cols):
        u = col / cols
        a, b = point(tl,tr,bl,br,u,y0), point(tl,tr,bl,br,u,1)
        add(f'<path d="M{a[0]:.1f} {a[1]:.1f} L{b[0]:.1f} {b[1]:.1f}" stroke="#ffffff" stroke-width="4" stroke-linecap="round"/>')
    for row in range(rows + 1):
        v = y0 + (1-y0) * row / rows
        a, b = point(tl,tr,bl,br,0,v), point(tl,tr,bl,br,1,v)
        add(f'<path d="M{a[0]:.1f} {a[1]:.1f} L{b[0]:.1f} {b[1]:.1f}" stroke="#ffffff" stroke-width="4" stroke-linecap="round"/>')
    # One crisp, slightly rounded outer edge over the grid.
    add(f'<path d="{path}" fill="none" stroke="{INK}" stroke-width="10" stroke-linejoin="round"/>')
    text(title_xy[0], title_xy[1], name, 46, WHITE, 700, "Arial,Helvetica,sans-serif")


# Stacked execution-log sheets. Every page has the same width and rounded
# corners; the front page naturally covers the lower outlines of the rear ones.
add('<g id="execution-log-stack" transform="translate(0,-35)">')
for y, h in [(108, 552), (158, 502), (208, 452)]:
    add(f'<rect x="102" y="{y}" width="476" height="{h}" rx="34" fill="url(#paper)" '
        f'stroke="{INK}" stroke-width="10" filter="url(#softShadow)"/>')
# Front sheet surface and its data.
add(f'<rect x="102" y="258" width="476" height="407" rx="34" fill="url(#paper)" stroke="{INK}" stroke-width="10"/>')
text(153, 310, "Session log", 32, INK, 700, "Menlo,Consolas,monospace")
log_lines = [
    "09:01 412 execve pwd",
    "09:03 418 execve ls",
    "09:06 421 openat README",
    "09:07 421 execve cat",
    "09:12 429 execve grep",
    "09:15 433 connect host",
    "09:18 436 execve curl",
    "09:19 436 exit 0",
]
for y, line in zip(range(350, 638, 36), log_lines):
    text(153, y, line, 28, INK, 500, "Menlo,Consolas,monospace")
add('</g>')

# The three-layer B/S/T feature matrix, drawn back to front.
B_PANEL = offset_panel(0, 0)
S_PANEL = offset_panel(163, -34)
T_PANEL = offset_panel(326, -67)
panel("T", *T_PANEL, PANEL_SHADES["T"], "#858a92", (1114, 187))
panel("S", *S_PANEL, PANEL_SHADES["S"], GREEN, (951, 220))
panel("B", *B_PANEL, PANEL_SHADES["B"], BLUE, (788, 254))

# Left-to-right data flow and split readouts.
add('<path d="M590 355 H738.5" fill="none" stroke="url(#pill)" stroke-width="13" stroke-linecap="round"/>')
add('<path d="M725 341 L745 355 L725 369" fill="none" stroke="url(#pill)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>')
add(f'<path d="M1438 390 H1571 Q1591 390 1591 370 V304 Q1591 284 1611 284 H1724.5" '
    f'fill="none" stroke="url(#pill)" stroke-width="13" stroke-linecap="round" stroke-linejoin="round"/>')
add(f'<path d="M1591 390 V493 Q1591 513 1611 513 H1724.5" '
    f'fill="none" stroke="url(#pill)" stroke-width="13" stroke-linecap="round" stroke-linejoin="round"/>')
add('<path d="M1711 270 L1731 284 L1711 298 M1711 499 L1731 513 L1711 527" '
    'fill="none" stroke="url(#pill)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>')

# Human / Agent header and icon split.
add('<rect x="1746" y="128" width="380" height="70" rx="35" fill="url(#pill)" filter="url(#softShadow)"/>')
text(1936, 173, "Human / Agent", 34, WHITE, 700, anchor="middle")
add('<g clip-path="url(#personRobotClip)"><rect x="1746" y="214" width="190" height="140" fill="url(#humanHalf)"/><rect x="1936" y="214" width="190" height="140" fill="url(#agentHalf)"/></g>')
add('<rect x="1746" y="214" width="380" height="140" rx="70" fill="none" stroke="#082144" stroke-width="8" filter="url(#softShadow)"/>')
add('<circle cx="1841" cy="259" r="23" fill="none" stroke="#ffffff" stroke-width="8"/>')
add('<path d="M1803 331 C1805 296 1818 284 1841 284 C1864 284 1877 297 1879 331 Z" fill="none" stroke="#ffffff" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>')
# Friendly, centered agent mark with evenly balanced rounded features.
add('<path d="M2031 258 V247" stroke="#ffffff" stroke-width="6" stroke-linecap="round"/>')
add('<circle cx="2031" cy="241" r="4.5" fill="#ffffff"/>')
add('<path d="M2010 258 H2052 Q2068 258 2068 274 V301 Q2068 317 2052 317 H2010 Q1994 317 1994 301 V274 Q1994 258 2010 258 Z" fill="none" stroke="#ffffff" stroke-width="7" stroke-linejoin="round"/>')
add('<path d="M1994 286 H1984 M2068 286 H2078 M2017 317 V330 M2045 317 V330" fill="none" stroke="#ffffff" stroke-width="6" stroke-linecap="round"/>')
add('<circle cx="2016" cy="281" r="4.5" fill="#ffffff"/><circle cx="2046" cy="281" r="4.5" fill="#ffffff"/>')
add('<path d="M2017 299 H2045" fill="none" stroke="#ffffff" stroke-width="6" stroke-linecap="round"/>')

# Association label and the two trace documents linked by a magnifier.
add('<rect x="1746" y="370" width="380" height="68" rx="34" fill="url(#pill)" filter="url(#softShadow)"/>')
text(1936, 413, "Trace association", 32, WHITE, 700, anchor="middle")
for x, color in [(1728, BLUE), (1998, GREEN)]:
    add(f'<path d="M{x+24} 451 H{x+93} L{x+124} 482 V562 Q{x+124} 575 {x+111} 575 H{x+24} Q{x+12} 575 {x+12} 562 V464 Q{x+12} 451 {x+24} 451 Z" '
        f'fill="url(#paper)" stroke="{INK}" stroke-width="10" stroke-linejoin="round" filter="url(#softShadow)"/>')
    add(f'<path d="M{x+93} 452 V482 H{x+123}" fill="none" stroke="{INK}" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>')
    for yy, ww in [(504,61),(525,61),(546,49)]:
        add(f'<path d="M{x+32} {yy} H{x+32+ww}" stroke="{color}" stroke-width="12" stroke-linecap="round"/>')
add('<circle cx="1921" cy="513" r="37" fill="#ffffff" stroke="url(#pill)" stroke-width="10" filter="url(#softShadow)"/>')
add('<path d="M1955 547 L1980 572" stroke="url(#pill)" stroke-width="12" stroke-linecap="butt"/>')

vector_elements = "\n".join(parts[1:])
svg = (
    parts[0]
    + '<g id="editable-vector-artwork">\n'
    + vector_elements
    + '\n</g>\n'
    + '<metadata>Editable flat-color vector artwork; no embedded raster reference or watermark.</metadata>\n'
    + '</svg>\n'
)
SVG.write_text(svg, encoding="utf-8")
for output_png in (PNG, EDITABLE_PNG):
    subprocess.run(["sips", "-s", "format", "png", str(SVG), "--out", str(output_png)], check=True, capture_output=True, text=True)
print(SVG)
print(PNG)
