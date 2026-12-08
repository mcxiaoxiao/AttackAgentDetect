#!/usr/bin/env python3
"""Shared-input identity and behavior schematic; SVG is the editable master."""
from pathlib import Path
import base64, subprocess, xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'research/paper/figures'; ICONS=OUT/'tool-icons'
SVG=OUT/'fingerprint-related-work-routes-v9.svg';PNG=OUT/'fingerprint-related-work-routes-v9.png';PDF=OUT/'fingerprint-related-work-routes-v9.pdf'
INK='#283a42'; MUTE='#60777d'; TEAL='#75a6a4'
p=['''<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="1072" viewBox="0 15 1500 670" role="img" aria-labelledby="title desc"><title id="title">Reference identity and behavioral comparison</title><desc id="desc">One shared input branches to identity matching and behavioral comparison. Route A compares with enrolled references; unseen configurations require an explicit open-set rejection rule.</desc><rect width="1500" height="760" fill="white"/>''']
def txt(x,y,s,size=23,weight=500,color=INK,anchor='start'):
 p.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Comic Sans MS, Chalkboard, Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
def box(x,y,w,h,fill='#fff',stroke=INK,sw=3,rx=15):
 p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def arrow(x,y,X,Y):
 p.append(f'<path d="M{x},{y} L{X-21},{Y} M{X-24},{Y-12} L{X},{Y} L{X-24},{Y+12}" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
def check_mark(x,y):
 p.append(f'<path d="M{x} {y+10} L{x+7} {y+17} L{x+22} {y}" fill="none" stroke="#3a9474" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>')
def cross_mark(x,y):
 p.append(f'<path d="M{x} {y} L{x+19} {y+19} M{x+19} {y} L{x} {y+19}" fill="none" stroke="#c65353" stroke-width="4.5" stroke-linecap="round"/>')
def icon(name,x,y,size):
 if name == 'zhipu-mark-white':
  data=base64.b64encode((ICONS/'zhipu-mark-white.png').read_bytes()).decode('ascii')
  p.append(f'<g aria-label="Zhipu logo"><title>Zhipu logo</title><rect x="{x}" y="{y}" width="{size}" height="{size}" fill="#000"/><image x="{x}" y="{y}" width="{size}" height="{size}" preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{data}"/></g>')
  return
 if name == 'gemini-color':
  p.append(f'<path d="M{x+size/2} {y+2} C{x+size/2-4} {y+size*.28} {x+size*.28} {y+size/2-4} {x+2} {y+size/2} C{x+size*.28} {y+size/2+4} {x+size/2-4} {y+size*.72} {x+size/2} {y+size-2} C{x+size/2+4} {y+size*.72} {x+size*.72} {y+size/2+4} {x+size-2} {y+size/2} C{x+size*.72} {y+size/2-4} {x+size/2+4} {y+size*.28} {x+size/2} {y+2} Z" fill="#4285f4"/>')
  return
 ET.register_namespace('', 'http://www.w3.org/2000/svg')
 root=ET.parse(ICONS/f'{name}.svg').getroot();inner=''.join(ET.tostring(c,encoding='unicode') for c in root).replace('currentColor',INK)
 p.append(f'<svg x="{x}" y="{y}" width="{size}" height="{size}" viewBox="{root.attrib["viewBox"]}" fill="{INK}">{inner}</svg>')
def character(x,y,w,masked=False):
 data=base64.b64encode((OUT/'llm-characters-reference-v1.png').read_bytes()).decode('ascii'); start=1086 if masked else 0
 p.append(f'<svg x="{x}" y="{y}" width="{w}" height="{w*724/1086:.1f}" viewBox="{start} 0 1086 724"><image width="2172" height="724" href="data:image/png;base64,{data}"/></svg>')
# Input group spans y=184..576, centered at y=380 on the shared canvas.
p.append('<g transform="translate(0,-25)">')
for x,y in [(28,190),(38,200),(48,210)]:box(x,y,190,329,'#f8faf9','#81908d',3)
box(58,220,190,329,'#fff',INK,4);txt(72,255,'Session log',23,700)
for i,(time,cmd) in enumerate([('09:01','pwd'),('09:03','ls'),('09:07','cat'),('09:12','grep'),('09:18','curl'),('09:21','find'),('09:24','python')]):
 txt(75,292+i*39,time,17,500,MUTE);txt(158,292+i*39,cmd,19,700)
box(262,220,122,329,'#f8fbfa')
icons=['chatgpt','claude-color','dsh','gemini-color','zhipu-mark-white','kimi','qwen','minimax-color','meta-color','mistral-color','gemma-color','bytedance-color']
for i,name in enumerate(icons): icon(name,273+(i%2)*55,229+(i//2)*52,39)
txt(323,576,'Model families',16,600,MUTE,'middle')
p.append('</g>')
# Broad, open arrowheads and a single split.
p.append(f'<path d="M395 380 H450" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round"/>')
p.append(f'<path d="M450 380 Q462 380 462 368 V175 Q462 163 474 163 H510 M450 380 Q462 380 462 392 V542 Q462 554 474 554 H510 M494 154 L510 163 L494 172 M494 545 L510 554 L494 563" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
# Route A
x=520
txt(x,50,'Route A · reference-based identity',25,700)
box(x,70,390,210,'#f4f8fb');txt(540,106,'Enrolled references  L',21,700)
for i,(label,col) in enumerate([('m1','#d2e6f5'),('m2','#e2eff9'),('m3','#d2e6f5'),('…','#e2eff9')]):
 box(541+i*70,124,55,48,col,'#527d9b',2,10);txt(568+i*70,157,label,21,700,'#315b76','middle')
txt(541,209,'Compare with query',19,600);txt(541,246,'Output: one identity in L',20,700,'#315b76')
arrow(919,175,976,175)
box(988,70,482,210,'#fff');character(998,83,146);txt(1126,124,'Enrolled',20,700,'#438675');txt(1126,153,'identity can be assigned',17,500);check_mark(1420,132)
character(998,172,146,True);txt(1126,206,'Unseen',20,700,'#ae7056');txt(1126,235,'open-set rejection needed',17,500);cross_mark(1423,211)
txt(520,315,'Route A assigns within its enrolled reference set.',18,600,'#79523e')
# Route B keeps original Human/Agent and query-candidate visual grammar.
txt(520,375,'Route B · behavioral fingerprint',25,700)
box(520,397,390,222,'#f4faf7');txt(540,434,'B / S / T profiles',21,700)
for i,(lab,col) in enumerate([('B','#a4cbd9'),('S','#aed7c4'),('T','#c9ced0')]):
 box(548+i*69,450,52,50,col,INK,2,9);txt(574+i*69,485,lab,24,700,'white','middle')
txt(540,542,'E: command / action evidence',18,600);txt(540,582,'No enrolled identity needed',18,600,'#438675')
p.append(f'<path d="M919 509 H924 Q936 509 936 497 V461 Q936 449 948 449 H976 M924 509 Q936 509 936 521 V557 Q936 569 948 569 H976 M961 441 L976 449 L961 457 M961 561 L976 569 L961 577" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
box(988,397,482,103,'#fff');txt(1007,431,'G1  ·  recorded mode',20,700)
box(1194,450,104,33,'#e7f1fd','#8ab8d2',2,16);txt(1246,472,'Human',17,700,'#315b76','middle')
box(1312,450,104,33,'#e2f4ec','#94c6b3',2,16);txt(1364,472,'Agent',17,700,'#438675','middle')
box(988,516,482,130,'#fff');txt(1007,550,'G2  ·  trace association',20,700)
nodes = [(1292,548,'A'), (1374,548,'B'), (1450,548,'C'), (1292,614,'D'), (1374,614,'E'), (1450,614,'F')]
for x, y, _ in nodes:
 p.append(f'<line x1="1216" y1="581" x2="{x}" y2="{y}" stroke="#86b9ad" stroke-width="2"/>')
for x, y, label in nodes:
 p.append(f'<circle cx="{x}" cy="{y}" r="10" fill="#a4d3c3" stroke="{INK}" stroke-width="1.3"/>')
 txt(x,y+5,label,12,700,INK,'middle')
p.append(f'<circle cx="1216" cy="581" r="12" fill="#e0effa" stroke="{INK}" stroke-width="1.5"/>');txt(1216,586,'q',13,700,INK,'middle')
txt(520,669,'G1: single trace   ·   G2: query and candidates',18,500,MUTE)
p.append('</svg>'); SVG.write_text('\n'.join(p),encoding='utf-8')
subprocess.run(['sips','-s','format','png',str(SVG),'--out',str(PNG)],check=True,capture_output=True)
subprocess.run(['sips','-s','format','pdf',str(SVG),'--out',str(PDF)],check=True,capture_output=True)
print(SVG);print(PNG);print(PDF)
