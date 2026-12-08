#!/usr/bin/env python3
"""Create the study-design figure with explicit single and paired inputs."""
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/paper/figures'
SVG=OUT/'fingerprint-study-design-v2.svg';PNG=OUT/'fingerprint-study-design-v2.png'
p=['''<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="930" viewBox="0 0 1600 620" role="img" aria-labelledby="title desc"><title id="title">Two experimental readouts</title><desc id="desc">A single trace supports recorded-mode estimation. A query and candidate trace provide command evidence and behavioral-profile differences to an association scorer.</desc><rect width="1600" height="620" fill="white"/>''']
ink='#283a42'
def t(x,y,s,size=24,weight=500,color=ink,anchor='start'):
 p.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Comic Sans MS, Chalkboard, Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
def box(x,y,w,h,fill='#fff'):
 p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="15" fill="{fill}" stroke="{ink}" stroke-width="3"/>')
def arrow(x,y,X,Y):
 p.append(f'<path d="M{x} {y} L{X-12} {Y}" stroke="#77aaa5" stroke-width="5" stroke-linecap="round"/><path d="M{X-15} {Y-8} L{X} {Y} L{X-15} {Y+8}" fill="none" stroke="#77aaa5" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
def doc(x,y,label):
 box(x,y,165,124,'#fbfcfb');t(x+17,y+30,label,19,700);t(x+17,y+62,'pwd  ls  cat',17);t(x+17,y+91,'grep  curl ...',17)
def blocks(x,y):
 for i,(a,c) in enumerate([('B','#a6cdd9'),('S','#b6daca'),('T','#d0d3d4')]):
  box(x+i*62,y,48,54,c);t(x+i*62+24,y+37,a,24,700,'#fff','middle')
t(38,48,'G1  ·  recorded-mode estimation',24,700)
doc(42,75,'Trace x');arrow(220,137,280,137)
box(292,78,232,118,'#f4faf7');t(308,111,'Windowed profile',20,700);blocks(315,126)
arrow(536,137,595,137);box(610,78,276,118,'#f4f8fb');t(628,119,'Single-trace classifier',20,700);t(628,157,'Human / Agent',20,600,'#578e83')
t(38,269,'G2  ·  pairwise trace retrieval',24,700)
doc(42,298,'Query x');doc(42,445,'Candidate y')
arrow(219,360,275,360);arrow(219,507,275,507)
box(285,292,393,264,'#f4faf7');t(306,330,'Pair features',22,700)
t(306,372,'E: command / action evidence',19,600);t(306,409,'B / S / T profile differences',19,600)
blocks(310,437);t(306,530,'Timing only when observable',17,500,'#637a80')
arrow(690,423,747,423);box(761,348,285,151,'#f4f8fb');t(780,389,'Pair scorer',23,700);t(780,424,'Rank candidates',20,600,'#578e83');t(780,460,'and evaluate links',20,500,'#637a80')
box(1100,100,443,409,'#fffaf3');t(1125,145,'Evaluation',24,700);t(1125,192,'Task or source holdouts',20,600);t(1125,234,'Training-fold selection',20,600);t(1125,275,'and threshold calibration',20,600);t(1125,335,'G1: source-label estimates',19);t(1125,379,'G2: same task and mode',19);t(1125,414,'define a benchmark match',19)
p.append('</svg>');SVG.write_text('\n'.join(p),encoding='utf-8')
subprocess.run(['sips','-s','format','png',str(SVG),'--out',str(PNG)],check=True,capture_output=True)
print(SVG);print(PNG)
