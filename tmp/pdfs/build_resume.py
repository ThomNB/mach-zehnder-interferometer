import json
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pypdf import PdfReader
import pypdfium2 as pdfium

ROOT = Path('/Users/zhudetong/Desktop/quantum experiment')
TMP = ROOT / 'tmp/pdfs'
OUT = ROOT / 'output/pdf/ThomasZhu_Resume_Physics_OnePage.pdf'
FONT_DIR = Path('/Users/zhudetong/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/libreoffice-headless/libreoffice/LibreOfficeDev.app/Contents/Resources/fonts/truetype')
for key, suffix in [('Serif','Regular'), ('Serif-Bold','Bold'), ('Serif-Italic','Italic')]:
    pdfmetrics.registerFont(TTFont(key, str(FONT_DIR / f'LiberationSerif-{suffix}.ttf')))

data = json.loads((TMP / 'resume_content.json').read_text())
W, H = 612, 792
LEFT, RIGHT = 34, 578
BODY_X, BULLET_X = 48, 39
BODY_WIDTH = RIGHT - BODY_X
SIZE, LEAD = 10.2, 12.0
audit = []

def width(s, font='Serif', size=SIZE):
    return pdfmetrics.stringWidth(s, font, size)

def wrap(s, available):
    lines = []
    for word in s.split():
        if not lines or width(lines[-1] + ' ' + word) > available:
            lines.append(word)
        else:
            lines[-1] += ' ' + word
    return lines

c = canvas.Canvas(str(OUT), pagesize=(W,H), pageCompression=1)
c.setTitle('Thomas Detong Zhu - Physics Resume')
c.setAuthor(data['name'])
c.setSubject('Physics, computational research, and data science')

def text(x, y, s, font='Serif', size=SIZE):
    c.setFont(font, size)
    c.drawString(x,y,s)

def right_text(y,s,font='Serif',size=SIZE):
    c.setFont(font,size)
    c.drawRightString(RIGHT,y,s)

y=759
c.setFont('Serif-Bold',21)
c.drawCentredString(W/2,y,data['name'])
y-=18
c.setFont('Serif',10.3)
c.drawCentredString(W/2,y,data['email'])
ew=width(data['email'],size=10.3)
c.linkURL('mailto:'+data['email'],(W/2-ew/2,y-2,W/2+ew/2,y+11),relative=0)
y-=23

def section(title):
    global y
    text(LEFT,y,title,'Serif-Bold',12)
    c.setLineWidth(.45)
    c.line(LEFT,y-3,RIGHT,y-3)
    y-=18

section('Education')
text(LEFT,y,'University of California, Berkeley','Serif-Bold',10.7)
right_text(y,'Aug 2026 - Present')
y-=12
text(LEFT,y,'Incoming freshman, planning to major in Physics and CS','Serif-Italic')
y-=15
text(LEFT,y,'BASIS International School Park Lane Harbour','Serif-Bold',10.7)
right_text(y,'Sep 2022 - Jun 2026')
y-=12
text(LEFT,y,'High School Diploma','Serif-Italic')
right_text(y,'GPA: 3.99/4.0','Serif-Italic')
y-=22

previous_section=None
for e in data['experiences']:
    if e['section'] != previous_section:
        if previous_section is not None:
            y-=5
        section(e['section'])
        previous_section=e['section']
    title_size=10.7
    date=data['project_date'] if e['index']==8 else e['date']
    assert width(e['title'],'Serif-Bold',title_size)+width(date)+12 <= RIGHT-LEFT
    text(LEFT,y,e['title'],'Serif-Bold',title_size)
    right_text(y,date)
    y-=11.7
    text(LEFT,y,e['role'],'Serif-Italic',9.9)
    y-=12
    for b in e['bullets']:
        lines=wrap(b,BODY_WIDTH)
        text(BULLET_X,y,'\u2022',size=9.1)
        ratios=[]
        for line in lines:
            text(BODY_X,y,line)
            ratios.append(round(width(line)/BODY_WIDTH,3))
            y-=LEAD
        audit.append({'entry':e['index'],'text':b,'lines':lines,'fill':ratios})
    y-=6.3

y-=2
section('Skills & Interests')
for label,value in data['skills']:
    text(LEFT,y,label+':','Serif-Bold',9.8)
    offset=width(label+': ','Serif-Bold',9.8)
    assert offset+width(value,size=9.8) <= RIGHT-LEFT, (label,offset+width(value,size=9.8))
    text(LEFT+offset,y,value,size=9.8)
    y-=12

assert y>=34, f'Page overflow: bottom {y}'
assert all(1 <= len(a['lines']) <= 2 for a in audit), 'Bullet exceeds two lines'
assert all(min(a['fill']) >= .85 for a in audit), 'Bullet has a short trailing line'
c.showPage()
c.save()
doc=PdfReader(str(OUT))
assert len(doc.pages)==1
render_doc=pdfium.PdfDocument(str(OUT))
render_doc[0].render(scale=2).to_pil().save(str(TMP / 'resume-preview.png'))
(TMP / 'line_audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps({'pages':len(doc.pages),'bottom':round(y,2),'font_size':SIZE,'bullets':len(audit),'line_audit':audit},indent=2))
