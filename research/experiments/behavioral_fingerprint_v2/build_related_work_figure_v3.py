#!/usr/bin/env python3
"""Render a shared-input, two-route comparison with illustrative LLM characters."""
from pathlib import Path
import base64, subprocess, xml.etree.ElementTree as ET
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'research/paper/figures'
ICONS = OUT / 'tool-icons'
SVG = OUT / 'fingerprint-related-work-routes-v3.svg'
PNG = OUT / 'fingerprint-related-work-routes-v3.png'
INK = '#283a42'
p = ['''<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="1140" viewBox="0 0 1600 760" role="img" aria-labelledby="title desc">
<title id="title">Two routes for analyzing execution traces</title><desc id="desc">A shared illustrative trace input branches to reference-based model identification and a behavioral comparison route. Known and masked characters symbolize enrolled and unseen configurations.</desc>
<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="7" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9" fill="#75a6a4" stroke="#355f62" stroke-width=".6"/></marker></defs>
<rect width="1600" height="760" fill="white"/>''']
def text(x,y,t,size=24,weight=500,color=INK,anchor='start'):
 p.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Comic Sans MS, Chalkboard, Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(t)}</text>')
def rect(x,y,w,h,fill='#fff',rx=18,stroke=INK,sw=3):
 p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
def line(x1,y1,x2,y2,arrow=False,color='#75a6a4',sw=4):
 p.append(f'<path d="M{x1},{y1} L{x2-12 if arrow else x2},{y2}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"/>')
 if arrow: p.append(f'<path d="M{x2-15} {y2-8} L{x2} {y2} L{x2-15} {y2+8}" fill="none" stroke="{color}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
def icon(name,x,y,size):
 ET.register_namespace('', 'http://www.w3.org/2000/svg')
 root=ET.parse(ICONS / f'{name}.svg').getroot(); inner=''.join(ET.tostring(c,encoding='unicode') for c in root).replace('currentColor',INK)
 p.append(f'<svg x="{x}" y="{y}" width="{size}" height="{size}" viewBox="{root.attrib["viewBox"]}" fill="{INK}">{inner}</svg>')
def character(x,y,w,masked):
 encoded=base64.b64encode((OUT/'llm-characters-reference-v1.png').read_bytes()).decode('ascii')
 start=1086 if masked else 0
 p.append(f'<svg x="{x}" y="{y}" width="{w}" height="{w*724/1086:.1f}" viewBox="{start} 0 1086 724"><image width="2172" height="724" href="data:image/png;base64,{encoded}"/></svg>')
# One shared input block, with a log stack and provider-family marks.
text(78,88,'Observed execution traces',28,700)
for x,y in [(70,136),(82,148),(94,160)]: rect(x,y,256,340,'#f8faf9',16,'#7b8583',3)
rect(106,172,256,340,'#fff',16,INK,4)
text(125,209,'Session log',25,700)
for i,(a,b) in enumerate([('09:01','pwd'),('09:03','ls'),('09:07','cat'),('09:12','grep'),('09:18','curl')]):
 text(128,250+i*39,a,19,500,'#66777b');text(232,250+i*39,b,21,700)
line(126,465,334,465,False,'#b6cfcb',3)
text(125,492,'commands · events',18,500,'#66777b')
# TRACE family marks: OpenAI, DeepSeek, Kimi, Qwen.
rect(385,183,80,295,'#f8fbfa',19,INK,3)
for i,name in enumerate(['chatgpt','dsh','kimi','qwen']): icon(name,400,200+i*66,50)
text(425,512,'Model families',16,600,'#66777b','middle')
line(476,331,525,331,True)
# Split to two routes; one shared observation input, no duplicated blocks.
p.append('<path d="M532 331 H559 Q570 331 570 320 V188 Q570 175 583 175 H617" fill="none" stroke="#75a6a4" stroke-width="4" stroke-linecap="round" marker-end="url(#arrow)"/>')
p.append('<path d="M532 331 H559 Q570 331 570 342 V501 Q570 514 583 514 H617" fill="none" stroke="#75a6a4" stroke-width="4" stroke-linecap="round" marker-end="url(#arrow)"/>')
p.append('<path d="M602 167 L617 175 L602 183 M602 506 L617 514 L602 522" fill="none" stroke="#75a6a4" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
text(620,78,'Route A · reference-based identity',25,700)
rect(620,98,316,154,'#f4f8fb',18)
text(640,139,'Compare with',23,700);text(640,170,'enrolled references',23,700)
text(640,209,'estimate model identity',19,500,'#657780')
line(946,175,992,175,True)
rect(1006,98,520,154,'#fff',18)
character(1025,114,151,False);character(1283,114,151,True)
text(1102,227,'Enrolled',20,700,'#3e8072','middle')
text(1361,227,'Unseen',20,700,'#a36a53','middle')
text(620,345,'Route B · behavioral comparison',25,700)
rect(620,365,316,175,'#f4faf7',18)
text(640,405,'E + B / S / T',23,700)
for i,(letter,c) in enumerate([('B','#8ab8cc'),('S','#9bcab6'),('T','#c3c7ca')]):
 rect(647+i*83,425,58,65,c,8,INK,2);text(676+i*83,469,letter,28,700,'#fff','middle')
line(946,450,992,450,True)
rect(1006,365,520,175,'#fff',18)
text(1030,402,'Compare candidate traces',23,700)
text(1030,433,'Recorded mode · pair ranking',19,500,'#657780')
for i,(lab,op) in enumerate([('A',1),('B',.7),('C',.4)]):
 y=461+i*25
 line(1160,486,1328,y,False,'#82b3af',2.5)
 p.append(f'<circle cx="{1338}" cy="{y}" r="11" fill="#a2d2c3" stroke="{INK}" stroke-width="1.8"/>')
 text(1338,y+5,lab,13,700,INK,'middle')
p.append(f'<circle cx="1150" cy="486" r="14" fill="#e9f3fa" stroke="{INK}" stroke-width="2"/>');text(1150,491,'q',14,700,INK,'middle')
text(620,610,'Identity and pairwise relations are distinct questions.',22,600,'#536a70')
text(620,647,'Out-of-reference cases may be rejected or misidentified.',18,500,'#657780')
p.append('</svg>')
SVG.write_text('\n'.join(p),encoding='utf-8')
subprocess.run(['sips','-s','format','png',str(SVG),'--out',str(PNG)],check=True,capture_output=True)
print(SVG);print(PNG)
