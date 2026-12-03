"""Génère reports/rapport_academique.docx à partir de reports/rapport_academique.md (source unique), figures incorporées."""
import re, subprocess, sys, tempfile
from pathlib import Path
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Cm, RGBColor

ROOT = Path(__file__).resolve().parents[1]; MD = ROOT / "reports/rapport_academique.md"; OUT = ROOT / "reports/rapport_academique.docx"
tmp = Path(tempfile.mkdtemp()) / "r.md"
tmp.write_text(re.sub(r"(!\[[^\]]*\]\([^)]+\))", r"\1{width=100%}", MD.read_text()))   # largeur des images (uniquement dans la copie temporaire)
subprocess.run(["pandoc", str(tmp), "-f", "markdown", "-o", str(OUT), "--resource-path", str(ROOT / "reports")], check=True)

d = Document(OUT)
for s in d.sections: s.left_margin = s.right_margin = Cm(2.2); s.top_margin = s.bottom_margin = Cm(2.2)
def S(name):
    m = {x.name.lower(): x for x in d.styles}
    return m.get(name.lower())

def font(style, name="Calibri", size=None, color=None, bold=None):
    f = style.font; f.name = name
    style.element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size: f.size = Pt(size)
    if color: f.color.rgb = RGBColor.from_string(color)
    if bold is not None: f.bold = bold
for nm in ("Normal", "Body Text", "First Paragraph", "Compact"):
    if S(nm) is not None: font(S(nm), size=10.5)
for nm, sz in (("Heading 1", 20), ("Heading 2", 15), ("Heading 3", 12.5)):
    font(S(nm), size=sz, color="0F2B46", bold=True)
for nm in ("Image Caption", "Figure", "Caption"):
    if S(nm) is not None: font(S(nm), size=9, color="444444")

def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor); tcPr.append(sh)
for t in d.tables:
    tbl = t._tbl; pr = tbl.tblPr; b = OxmlElement("w:tblBorders")
    for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
        x = OxmlElement(f"w:{e}"); x.set(qn("w:val"), "single"); x.set(qn("w:sz"), "4"); x.set(qn("w:color"), "9AA8BA"); b.append(x)
    pr.append(b); t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(t.rows):
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
                    if i == 0: r.font.bold = True; r.font.color.rgb = RGBColor(255, 255, 255)
            if i == 0: shade(c, "0F2B46")
            elif i % 2 == 0: shade(c, "F1F5F9")
for p in d.paragraphs:                       # images centrées, légendes centrées
    if p._p.xpath(".//pic:pic") or p.style.name in ("Image Caption", "Figure", "Caption"):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
d.core_properties.title = "Maintenance prédictive industrielle : estimation de la RUL (Random Forest vs LSTM)"
d.save(OUT); print("OK", OUT, f"{OUT.stat().st_size/1e6:.1f} Mo")
