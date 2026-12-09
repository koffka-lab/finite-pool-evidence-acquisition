from pathlib import Path
from xml.sax.saxutils import escape
import hashlib
import json

import fitz
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / 'cover_letter_content.json').read_text())
font_root = Path('/usr/share/fonts/truetype/liberation2')
if not (font_root / 'LiberationSerif-Regular.ttf').exists():
    font_root = next(Path('/usr/share/fonts').rglob('LiberationSerif-Regular.ttf')).parent
for name, filename in [
    ('LetterSerif', 'LiberationSerif-Regular.ttf'),
    ('LetterSerif-Bold', 'LiberationSerif-Bold.ttf'),
    ('LetterSerif-Italic', 'LiberationSerif-Italic.ttf'),
]:
    pdfmetrics.registerFont(TTFont(name, str(font_root / filename)))
pdfmetrics.registerFontFamily('LetterSerif', normal='LetterSerif', bold='LetterSerif-Bold', italic='LetterSerif-Italic')

body = ParagraphStyle('Body', fontName='LetterSerif', fontSize=11, leading=13.7,
                      spaceAfter=9, alignment=TA_LEFT, textColor=colors.black)
date = ParagraphStyle('Date', parent=body, alignment=TA_RIGHT, spaceAfter=5)
recipient = ParagraphStyle('Recipient', parent=body, spaceAfter=10)
salutation = ParagraphStyle('Salutation', parent=body, spaceAfter=9)
materials = ParagraphStyle('Materials', parent=body, fontSize=9.7, leading=12.3, spaceAfter=10)
signature = ParagraphStyle('Signature', parent=body, fontSize=10.5, leading=12.4, spaceAfter=0)

path = ROOT / 'KAIS_Cover_Letter_Novelty_and_Contributions.pdf'
doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=49, rightMargin=49,
                        topMargin=39, bottomMargin=39,
                        title='KAIS cover letter - Certified Evidence Acquisition with Cost-Aware Semantic Calibration',
                        author=data['author'], subject='Novelty, contributions and relevance to Knowledge and Information Systems')
story = [Paragraph(escape(data['date']), date),
         Paragraph(escape(data['recipient'][0])+'<br/><i>'+escape(data['recipient'][1])+'</i>', recipient),
         Paragraph(escape(data['salutation']), salutation)]
openings = ['The principal theoretical contribution', 'The complementary methodological contribution',
            'The empirical contribution', 'The relevance to KAIS is direct.']
for i, paragraph in enumerate(data['paragraphs']):
    text = escape(paragraph)
    if i == 0:
        title = 'Certified Evidence Acquisition with Cost-Aware Semantic Calibration'
        text = text.replace('&quot;'+title+'&quot;', '<b>'+title+'</b>')
        text = text.replace('"'+title+'"', '<b>'+title+'</b>')
    for opening in openings:
        text = text.replace(opening, '<b>'+opening+'</b>', 1)
    story.append(Paragraph(text, body))
link_label = 'github.com/koffka-lab/finite-pool-evidence-acquisition (kais-2026-12-09)'
story.append(Paragraph('<b>Research materials:</b> <link href="'+escape(data['release_url'])+'">'+escape(link_label)+'</link>', materials))
story.append(Paragraph(escape(data['closing'])+'<br/><b>'+escape(data['author'])+'</b><br/>'
                       +'<br/>'.join(escape(x) for x in data['affiliation'])+'<br/>'
                       +'<link href="mailto:'+escape(data['email'])+'">'+escape(data['email'])+'</link>', signature))
doc.build(story)
pdf = fitz.open(path)
assert len(pdf) == 1, f'Expected one page; produced {len(pdf)}'
page = pdf[0]
rects = [fitz.Rect(block[:4]) for block in page.get_text('blocks')]
assert min(r.x0 for r in rects) >= 49
assert max(r.x1 for r in rects) <= A4[0]-49
assert max(r.y1 for r in rects) < A4[1]-39
page.get_pixmap(matrix=fitz.Matrix(1.8,1.8), alpha=False).save(ROOT / 'cover_letter_page_1.png')
(ROOT / 'extracted_text.txt').write_text(page.get_text())
verification = {
    'pages': len(pdf), 'bytes': path.stat().st_size,
    'body_words': sum(len(x.split()) for x in data['paragraphs']),
    'total_words': len(page.get_text().split()),
    'last_text_y': max(r.y1 for r in rects),
    'links': [x.get('uri') for x in page.get_links()],
    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()
}
(ROOT / 'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
print(json.dumps(verification, indent=2))
