#!/usr/bin/env python3
"""Create a shared-input comparison with explicit closed-set identity limits."""
from pathlib import Path
import base64, subprocess, xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/paper/figures'; ICONS=OUT/'tool-icons'
SVG=OUT/'fingerprint-related-work-routes-v4.svg'; PNG=OUT/'fingerprint-related-work-routes-v4.png'
INK='#283a42'; MUTE='#60777d'; TEAL='#75a6a4'
p=['''<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="1485" viewBox="0 0 1600 990" role="img" aria-labelledby="title desc"><title id="title">Reference identity and behavioral comparison</title><desc id="desc">Shared execution traces lead to two distinct routes. Reference matching assigns an enrolled identity and cannot identify an unenrolled configuration. Behavioral profiling supports separately evaluated mode estimation and benchmark pair retrieval.</desc><rect width="1600" height="990" fill="white"/>''']
def txt(x,y,s,size=23,weight=500,color=INK,anchor='start'):
 p.append(f'<text x="{x}" y="{y}" fill="{color}" font-family="Comic Sans MS, Chalkboard, Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
def box(x,y,w,h,fill='#fff',stroke=INK,sw=3,rx=16,dash=None):
 p.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')
def arrow(x,y,X,Y):
 p.append(f'<path d="M{x},{y} L{X-14},{Y} M{X-16},{Y-8} L{X},{Y} L{X-16},{Y+8}" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
def icon(name,x,y,size):
 ET.register_namespace('', 'http://www.w3.org/2000/svg')
 root=ET.parse(ICONS/f'{name}.svg').getroot();inner=''.join(ET.tostring(c,encoding='unicode') for c in root).replace('currentColor',INK)
 p.append(f'<svg x="{x}" y="{y}" width="{size}" height="{size}" viewBox="{root.attrib["viewBox"]}" fill="{INK}">{inner}</svg>')
def character(x,y,w,masked=False):
 data=base64.b64encode((OUT/'llm-characters-reference-v1.png').read_bytes()).decode('ascii');start=1086 if masked else 0
 p.append(f'<svg x="{x}" y="{y}" width="{w}" height="{w*724/1086:.1f}" viewBox="{start} 0 1086 724"><image width="2172" height="724" href="data:image/png;base64,{data}"/></svg>')
# Shared illustrative input.
txt(47,95,'Observed traces',27,700)
for x,y in [(42,148),(54,160),(66,172)]: box(x,y,217,320,'#f8faf9','#81908d',3)
box(78,184,217,320,'#fff',INK,4)
txt(95,222,'Session log',23,700)
for i,(time,cmd) in enumerate([('09:01','pwd'),('09:03','ls'),('09:07','cat'),('09:12','grep'),('09:18','curl')]):
 txt(98,265+i*36,time,17,500,MUTE);txt(192,265+i*36,cmd,20,700)
txt(96,480,'commands · events',17,600,MUTE)
box(316,203,74,272,'#f8fbfa')
for i,name in enumerate(['chatgpt','dsh','kimi','qwen']): icon(name,328,216+i*61,49)
txt(353,505,'model families',15,600,MUTE,'middle')
arrow(398,340,445,340)
p.append(f'<path d="M445 340 H457 Q470 340 470 327 V218 Q470 205 483 205 H512 M445 340 H457 Q470 340 470 353 V650 Q470 663 483 663 H512 M498 197 L512 205 L498 213 M498 655 L512 663 L498 671" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
# Route A: identity library and outputs. Closed-set assignment is not open-set detection.
txt(515,62,'Route A  ·  reference-based model identity',26,700)
box(516,90,432,231,'#f4f8fb');txt(538,126,'Enrolled reference set  L',22,700)
for i,(label,col) in enumerate([('m₁','#d2e6f5'),('m₂','#e2eff9'),('m₃','#d2e6f5'),('…','#e2eff9')]):
 box(544+i*72,145,57,51,col,'#527d9b',2,11);txt(572+i*72,180,label,22,700,'#315b76','middle')
txt(538,228,'Compare query with references',19,600)
txt(538,263,'Output: one identity in L',20,700,'#315b76')
txt(538,296,'ŷ = argmax score over L',18,500,MUTE)
arrow(960,205,1004,205)
box(1018,90,530,231,'#fff')
character(1030,110,132);txt(1150,143,'Enrolled configuration',20,700,'#438675')
txt(1150,174,'can be assigned an identity in L',17,500)
character(1030,198,132,True);txt(1150,226,'Unseen configuration',20,700,'#ae7056')
txt(1150,254,'no identity for it exists in L',17,600)
txt(1150,280,'closed-set rule may misassign it',17,500,MUTE)
box(516,343,1032,51,'#fff8ed','#dfb58f',2,12)
txt(535,376,'Only enrolled identities are available; rejection requires an additional open-set mechanism.',18,600,'#79523e')
# Route B: reusable measurement and two distinct output tasks.
txt(515,461,'Route B  ·  behavioral comparison',26,700)
box(516,489,432,305,'#f4faf7');txt(538,530,'Extract observable measurements',21,700)
txt(538,570,'B / S / T profile per trace',20,600)
for i,(label,col) in enumerate([('B','#a4cbd9'),('S','#aed7c4'),('T','#c9ced0')]):
 box(549+i*71,592,56,57,col,INK,2,9);txt(577+i*71,632,label,24,700,'white','middle')
txt(538,686,'E: command / action evidence',19,600)
txt(538,726,'Timing only when observed',18,500,MUTE)
txt(538,765,'No model identity required',18,600,'#438675')
p.append(f'<path d="M960 642 H974 Q986 642 986 630 V568 Q986 556 998 556 H1004 M974 642 Q986 642 986 654 V706 Q986 718 998 718 H1004 M990 548 L1004 556 L990 564 M990 710 L1004 718 L990 726" fill="none" stroke="{TEAL}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>')
box(1018,489,530,135,'#fff');txt(1038,526,'G1  ·  recorded mode',21,700)
txt(1038,558,'one trace → Human / Agent estimate',18,500)
txt(1038,592,'evaluated separately from G2',17,500,MUTE)
box(1018,642,530,152,'#fff');txt(1038,679,'G2  ·  pairwise retrieval',21,700)
txt(1038,714,'query + candidate → rank / link score',18,500)
txt(1038,750,'match: same task and recorded mode',17,500,MUTE)
box(516,828,1032,79,'#f8faf9','#bed1cb',2,12)
txt(535,860,'Different questions; neither route establishes a shared real-world activity.',18,600,'#536a70')
txt(535,890,'Illustrative traces and model-family marks; evidence depends on the observation setting.',17,500,MUTE)
p.append('</svg>');SVG.write_text('\n'.join(p),encoding='utf-8')
subprocess.run(['sips','-s','format','png',str(SVG),'--out',str(PNG)],check=True,capture_output=True)
print(SVG);print(PNG)
