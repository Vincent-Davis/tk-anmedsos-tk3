"""Build the TK3 report from report.md into the ACM v3 template, preserving its styles.

report.md conventions
  # Title / ## SECTION (Head1) / ### Subsection (Head2)
  ABSTRACT: ... and KEYWORDS: ... lines before the first section
  [@key] or [@key1; @key2] citations, numbered by the sorted reference list
  *text* italic
  [[FIG:file.png|width_inches|caption]]  figure with caption below
  [[TAB:name|caption]]                    table from tables.json, caption above
"""
import hashlib
import json
import re
import subprocess
from copy import deepcopy
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from lxml import etree
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = HERE / "acm_template_v3.docx"
TEMPLATE_SHA = "6946c31f5f17d5ba1a37f8abf6589465c69ce6c46197488edbf2e6a5437dba80"
OUT = ROOT / "outputs/report"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = {"w": W}
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
AUTHORS = [("Yosia Joseph Chandra", "2306203583, yosia.joseph@ui.ac.id, Program Studi Ilmu Komputer"),
           ("Vincent Davis Leonard Tjoeng", "2306275014, vincent.davis@ui.ac.id, Program Studi Ilmu Komputer"),
           ("Muhammad Luthfi Febriyan", "2306245913, muhammad.luthfi39@ui.ac.id, Program Studi Sistem Informasi"),
           ("Farrell Zidane Raihandrawan", "2306275600, farrell.zidane31@ui.ac.id, Program Studi Sistem Informasi")]


def el(name, **attrs):
    return etree.Element(f"{{{W}}}{name}", {f"{{{W}}}{k}": str(v) for k, v in attrs.items()})


class Doc:
    def __init__(self):
        assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() == TEMPLATE_SHA
        with ZipFile(TEMPLATE) as z:
            self.parts = {n: z.read(n) for n in z.namelist()}
        self.doc = etree.fromstring(self.parts["word/document.xml"])
        self.body = self.doc.find("w:body", NS)
        self.source = [deepcopy(c) for c in self.body]
        self.out, self.prose, self.rels, self.media = [], [], [], {}
        self.figure_no = self.table_no = 0
        self.links = {}

    def runs(self, p, text, rpr=None):
        """Append runs with *italic* support and hyperlinks for bare URLs."""
        for chunk in re.split(r"(\*[^*]+\*|https?://\S+[^\s.,;)])", text):
            if not chunk:
                continue
            italic = chunk.startswith("*") and chunk.endswith("*") and len(chunk) > 2
            value = chunk[1:-1] if italic else chunk
            r = el("r")
            props = deepcopy(rpr) if rpr is not None else el("rPr")
            if italic:
                props.append(el("i"))
            if len(props):
                r.append(props)
            t = el("t")
            t.text = value
            t.set(XML_SPACE, "preserve")
            r.append(t)
            if re.match(r"https?://", chunk):
                rid = self.links.setdefault(chunk, f"rIdLink{len(self.links) + 1}")
                link = el("hyperlink")
                link.set(f"{{{R}}}id", rid)
                link.append(r)
                p.append(link)
            else:
                p.append(r)
        self.prose.append(re.sub(r"\*", "", text))

    def clone(self, index, text):
        p = deepcopy(self.source[index])
        ppr = p.find("w:pPr", NS)
        rpr = p.find(".//w:r/w:rPr", NS)
        for child in list(p):
            if child is not ppr:
                p.remove(child)
        self.runs(p, text, rpr)
        self.out.append(p)

    def styled(self, style, text, keep_next=False):
        p = el("p")
        ppr = el("pPr")
        ppr.append(el("pStyle", val=style))
        if keep_next:
            ppr.append(el("keepNext"))
        p.append(ppr)
        self.runs(p, text)
        self.out.append(p)

    def figure(self, path: Path, width_in: float, caption: str):
        self.figure_no += 1
        img = Image.open(path)
        cx = int(width_in * 914400)
        cy = int(cx * img.height / img.width)
        rid = f"rIdFig{self.figure_no}"
        name = f"media/fig{self.figure_no}.png"
        self.media[name] = path.read_bytes()
        self.rels.append((rid, "image", name))
        p = el("p")
        ppr = el("pPr")
        ppr.append(el("keepNext"))
        ppr.append(el("jc", val="center"))
        p.append(ppr)
        p.append(etree.fromstring(f'''<w:r xmlns:w="{W}" xmlns:r="{R}"><w:drawing><wp:inline xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{100 + self.figure_no}" name="Gambar {self.figure_no}" descr="{caption.replace('"', "'")}"/><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="0" name="{path.name}"/><pic:cNvPicPr/></pic:nvPicPr><pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill><pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>'''))
        self.out.append(p)
        self.styled("FigureCaption", f"Gambar {self.figure_no}. {caption}")

    def table(self, rows, widths, caption):
        self.table_no += 1
        self.styled("TableCaption", f"Tabel {self.table_no}. {caption}", keep_next=True)
        tbl = el("tbl")
        props = el("tblPr")
        props.append(el("tblStyle", val="TableGrid"))
        props.append(el("tblW", w=sum(widths), type="dxa"))
        props.append(el("jc", val="center"))
        tbl.append(props)
        grid = el("tblGrid")
        for w in widths:
            grid.append(el("gridCol", w=w))
        tbl.append(grid)
        for i, row in enumerate(rows):
            tr = el("tr")
            if i == 0:
                trp = el("trPr")
                trp.append(el("tblHeader"))
                tr.append(trp)
            for w, value in zip(widths, row):
                tc = el("tc")
                tcp = el("tcPr")
                tcp.append(el("tcW", w=w, type="dxa"))
                if i == 0:
                    tcp.append(el("shd", val="clear", color="auto", fill="E7E7E7"))
                tc.append(tcp)
                p = el("p")
                ppr = el("pPr")
                ppr.append(el("pStyle", val="TableCell"))
                if i < len(rows) - 1:
                    ppr.append(el("keepNext"))
                ppr.append(el("ind", firstLine="0"))
                ppr.append(el("jc", val="left"))  # justified short cells stretch word spacing
                p.append(ppr)
                rpr = el("rPr")
                if i == 0:
                    rpr.append(el("b"))
                self.runs(p, str(value), rpr)
                tc.append(p)
                tr.append(tc)
            tbl.append(tr)
        self.out.append(tbl)

    def save(self, target: Path):
        last = self.source[-1]  # sectPr
        for c in list(self.body):
            self.body.remove(c)
        for c in self.out:
            self.body.append(c)
        self.body.append(deepcopy(last))
        self.parts["word/document.xml"] = etree.tostring(self.doc, xml_declaration=True, encoding="UTF-8", standalone=True)
        rels = etree.fromstring(self.parts["word/_rels/document.xml.rels"])
        PR = "http://schemas.openxmlformats.org/package/2006/relationships"
        for rid, kind, target_name in self.rels:
            etree.SubElement(rels, f"{{{PR}}}Relationship", Id=rid,
                             Type=f"http://schemas.openxmlformats.org/officeDocument/2006/relationships/{kind}", Target=target_name)
        for url, rid in self.links.items():
            etree.SubElement(rels, f"{{{PR}}}Relationship", Id=rid,
                             Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink",
                             Target=url, TargetMode="External")
        self.parts["word/_rels/document.xml.rels"] = etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone=True)
        types = etree.fromstring(self.parts["[Content_Types].xml"])
        CT = "http://schemas.openxmlformats.org/package/2006/content-types"
        if not any(d.get("Extension") == "png" for d in types):
            etree.SubElement(types, f"{{{CT}}}Default", Extension="png", ContentType="image/png")
        self.parts["[Content_Types].xml"] = etree.tostring(types, xml_declaration=True, encoding="UTF-8", standalone=True)
        for name, data in self.media.items():
            self.parts[f"word/{name}"] = data
        with ZipFile(target, "w", ZIP_DEFLATED) as z:
            for name, data in self.parts.items():
                z.writestr(name, data)


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    refs = json.loads((HERE / "references.json").read_text())
    order = sorted(refs, key=lambda k: refs[k]["sort"].lower())
    number = {k: i + 1 for i, k in enumerate(order)}
    tables = json.loads((ROOT / "outputs/tables/report_tables.json").read_text())
    text = (HERE / "report.md").read_text()
    cited = set()

    def cite(match):
        keys = [k.strip().lstrip("@") for k in match.group(1).split(";")]
        missing = [k for k in keys if k not in number]
        assert not missing, f"unknown citation keys {missing}"
        cited.update(keys)
        nums = sorted(number[k] for k in keys)
        return "[" + ",".join(map(str, nums)) + "]"

    text = re.sub(r"\[(@[^\]]+)\]", cite, text)
    d = Doc()
    lines = [ln.rstrip() for ln in text.splitlines()]
    title = next(ln[2:] for ln in lines if ln.startswith("# "))
    d.clone(0, title)
    d.clone(1, "Tugas Kelompok 3 Analitika Media Sosial")
    for i, (name, aff) in enumerate(AUTHORS):
        d.clone(2 + 2 * i, name)
        d.clone(3 + 2 * i, aff)
    words_main = 0
    after_heading = False
    section = None
    for ln in lines:
        if not ln or ln.startswith("# ") or ln.startswith("<!--"):
            continue
        if ln.startswith("ABSTRACT:"):
            d.clone(10, ln[len("ABSTRACT:"):].strip())
            continue
        if ln.startswith("KEYWORDS:"):
            d.clone(11, "Kata Kunci: " + ln[len("KEYWORDS:"):].strip())
            continue
        if ln.startswith("## "):
            section = ln[3:].strip()
            d.styled("Head1", section, keep_next=True)
            after_heading = True
            continue
        if ln.startswith("### "):
            d.styled("Head2", ln[4:].strip(), keep_next=True)
            after_heading = True
            continue
        m = re.match(r"\[\[FIG:([^|]+)\|([^|]+)\|(.+)\]\]$", ln)
        if m:
            d.figure(ROOT / "outputs/figures" / m.group(1), float(m.group(2)), m.group(3))
            continue
        m = re.match(r"\[\[TAB:([^|]+)\|(.+)\]\]$", ln)
        if m:
            t = tables[m.group(1)]
            d.table(t["rows"], t["widths"], m.group(2))
            continue
        before = len(d.prose)
        d.styled("PostHeadPara" if after_heading else "Para", ln)
        words_main += len(re.findall(r"\S+", d.prose[before]))
        after_heading = False
    d.styled("ReferenceHead", "DAFTAR PUSTAKA")
    uncited = [k for k in order if k not in cited]
    assert not uncited, f"references never cited: {uncited}"
    for k in order:
        d.styled("Bibentry", refs[k]["acm"])
    target = OUT / "Laporan_TK3_Analisis_AI_Pekerjaan.docx"
    d.save(target)
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(OUT), str(target)],
                   check=True, capture_output=True)
    abstract = next((ln for ln in lines if ln.startswith("ABSTRACT:")), "")
    stats = {"words_body_excluding_abstract_and_refs": words_main,
             "abstract_words": len(abstract.split()) - 1, "figures": d.figure_no, "tables": d.table_no,
             "references": len(order)}
    (OUT / "build_stats.json").write_text(json.dumps(stats, indent=1))
    print(target, stats)


if __name__ == "__main__":
    build()
