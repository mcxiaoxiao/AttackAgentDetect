#!/usr/bin/env python3
"""Shared-input identity and behavior schematic; SVG is the editable master."""
from pathlib import Path
import base64, subprocess, xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'research/paper/figures'; ICONS=OUT/'tool-icons'
SVG=OUT/'fingerprint-related-work-routes-v9.svg';PNG=OUT/'fingerprint-related-work-routes-v9.png';PDF=OUT/'fingerprint-related-work-routes-v9.pdf'
INK='#283a42'; MUTE='#60777d'; TEAL='#75a6a4'
p=['''<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="1032" viewBox="0 15 1500 645" role="img" aria-labelledby="title desc"><title id="title">Reference identity and behavioral comparison</title><desc id="desc">One shared input branches to identity matching and behavioral comparison. Route A compares with enrolled references; unseen configurations require an explicit open-set rejection rule.</desc><rect width="1500" height="760" fill="white"/>''']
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
# Keep the shared input centered between the two route rows.
p.append('<g transform="translate(0,-17)">')
for x,y in [(28,190),(38,200),(48,210)]:box(x,y,190,329,'#f8faf9','#81908d',3)
box(58,220,190,329,'#fff',INK,4);txt(72,255,'Session log',23,700)
for i,(time,cmd) in enumerate([('09:01','pwd'),('09:03','ls'),('09:07','cat'),('09:12','grep'),('09:18','curl'),('09:21','find'),('09:24','python')]):
 txt(75,292+i*39,time,17,500,MUTE);txt(158,292+i*39,cmd,19,700)
box(262,220,122,329,'#f8fbfa')
icons=['chatgpt','claude-color','dsh','gemini-color','zhipu-mark-white','kimi','qwen','minimax-color','meta-color','mistral-color','gemma-color','bytedance-color']
for i,name in enumerate(icons): icon(name,273+(i%2)*55,229+(i//2)*52,39)
txt(323,576,'Model families',16,600,MUTE,'middle')
p.append('</g>')
# Broad, open arrowheads and a balanced split around the input center.
p.append(f'<path d="M395 368 H450" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round"/>')
p.append(f'<path d="M450 368 Q462 368 462 356 V242 Q462 230 474 230 H510 M450 368 Q462 368 462 380 V494 Q462 506 474 506 H510 M494 221 L510 230 L494 239 M494 497 L510 506 L494 515" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
# Route A
x=520
txt(x,104,'Route A · reference-based identity',25,700)
box(x,125,390,210,'#f4f8fb');txt(540,161,'Enrolled references  L',21,700)
for i,(label,col) in enumerate([('m1','#d2e6f5'),('m2','#e2eff9'),('m3','#d2e6f5'),('…','#e2eff9')]):
 box(541+i*70,179,55,48,col,'#527d9b',2,10);txt(568+i*70,212,label,21,700,'#315b76','middle')
txt(541,264,'Compare with query',19,600);txt(541,301,'Output: one identity in L',20,700,'#315b76')
arrow(919,230,976,230)
box(988,125,482,210,'#fff');character(998,138,146);txt(1126,179,'Enrolled',20,700,'#438675');txt(1126,208,'identity can be assigned',17,500);check_mark(1420,187)
character(998,227,146,True);txt(1126,262,'Unseen',20,700,'#ae7056');txt(1126,291,'open-set rejection needed',17,500);cross_mark(1423,267)
# Route B keeps original Human/Agent and query-candidate visual grammar.
txt(520,373,'Route B · behavioral fingerprint',25,700)
box(520,395,390,222,'#f4faf7');txt(540,432,'B / S / T profiles',21,700)
for i,(lab,col) in enumerate([('B','#a4cbd9'),('S','#aed7c4'),('T','#c9ced0')]):
 box(548+i*69,448,52,50,col,INK,2,9);txt(574+i*69,483,lab,24,700,'white','middle')
txt(540,545,'E: command / action evidence',18,600);txt(540,585,'No enrolled identity needed',18,600,'#438675')
p.append(f'<path d="M919 506 H924 Q936 506 936 494 V462 Q936 450 948 450 H976 M924 506 Q936 506 936 518 V556 Q936 568 948 568 H976 M961 442 L976 450 L961 458 M961 560 L976 568 L961 576" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
box(988,395,482,103,'#fff');txt(1007,429,'G1  ·  recorded mode',20,700)
box(1194,448,104,33,'#e7f1fd','#8ab8d2',2,16);txt(1246,470,'Human',17,700,'#315b76','middle')
box(1312,448,104,33,'#e2f4ec','#94c6b3',2,16);txt(1364,470,'Agent',17,700,'#438675','middle')
box(988,511,482,130,'#fff');txt(1007,545,'G2  ·  trace association',20,700)
nodes = [(1292,543,'A'), (1374,543,'B'), (1450,543,'C'), (1292,609,'D'), (1374,609,'E'), (1450,609,'F')]
query_x, query_y = 1216, 576
for x, y, _ in nodes:
 p.append(f'<line x1="{query_x}" y1="{query_y}" x2="{x}" y2="{y}" stroke="#86b9ad" stroke-width="2"/>')
for x, y, label in nodes:
 p.append(f'<circle cx="{x}" cy="{y}" r="10" fill="#a4d3c3" stroke="{INK}" stroke-width="1.3"/>')
 txt(x,y+5,label,12,700,INK,'middle')
p.append(f'<circle cx="{query_x}" cy="{query_y}" r="12" fill="#e0effa" stroke="{INK}" stroke-width="1.5"/>');txt(query_x,query_y+5,'q',13,700,INK,'middle')
p.append('</svg>'); SVG.write_text('\n'.join(p),encoding='utf-8')
subprocess.run(['sips','-s','format','png',str(SVG),'--out',str(PNG)],check=True,capture_output=True)
subprocess.run(['sips','-s','format','pdf',str(SVG),'--out',str(PDF)],check=True,capture_output=True)
print(SVG);print(PNG);print(PDF)
