#!/usr/bin/env python3
"""PDF -> clean paragraph text (books/<name>.txt) plus a per-page record for review.

Drops: running headers, page numbers, e-book stamps, headings, indented block quotations
(Bible etc.), notes in smaller type. Rejoins hyphenated words, merges paragraphs that run over
a page break, and restores small-caps chapter openers to normal case.

  python extract_books.py extract            # all books in BOOKS
  python extract_books.py extract jesus      # one book
Needs: pip install pymupdf
"""
import argparse, collections, glob, json, os, re, sys
import pymupdf

SRC = os.path.expanduser("~/downloads/ehrman_owned")
OUT = os.path.expanduser("~/style-rewriter")

# short name -> (filename glob, first and last 0-based PDF page to use (None = all))
BOOKS = {
    "jesus":    ("Jesus_Apocalyptic_Prophet*.pdf", None),
    "lostchr":  ("Lost_Christianities*.pdf", None),
    "ppm":      ("Peter,_Paul_and_Mary_Magdalene*.pdf", None),
    "judas":    ("The_Lost_Gospel_of_Judas*.pdf", None),
    "davinci":  ("Truth_and_Fiction_in_the_Da_Vinci_Code*.pdf", None),
}

STAMP = re.compile(r"Ehrman, Bart D|ProQuest Ebook Central|Created from bowdoin|All rights reserved|"
                   r"intentionally left blank", re.I)


def page_blocks(page, body_size=None):
    """Yield dicts: text lines (with x0), bbox, mean font size, for each text block on a page."""
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b.get("type") != 0:
            continue
        lines, sizes = [], []
        for l in b["lines"]:
            spans = [s for s in l["spans"]
                     if not (body_size and (s["size"] < body_size * 0.8 or (s["flags"] & 1 and s["size"] < body_size * 0.95)))]
            t = "".join(s["text"] for s in spans)
            if t.strip():
                lines.append((l["bbox"][0], t.strip()))
                sizes += [s["size"] for s in spans for _ in s["text"].strip()]
        if lines:
            out.append({"x0": b["bbox"][0], "y0": b["bbox"][1], "y1": b["bbox"][3], "lines": lines,
                        "size": sum(sizes) / max(1, len(sizes))})
    return out


def body_stats(doc):
    sizes, x0s = collections.Counter(), collections.Counter()
    for p in doc:
        for b in page_blocks(p):
            if len(b["lines"]) >= 4:
                sizes[round(b["size"], 1)] += len(b["lines"])
                x0s[round(b["x0"])] += len(b["lines"])
    return sizes.most_common(1)[0][0], x0s.most_common(1)[0][0]


def join_lines(lines):
    """Join physical lines of one paragraph; rejoin hyphenated words (decided later)."""
    s = ""
    for _, t in lines:
        t = t.replace("\xad", "\u0001")            # soft hyphen marker
        if s.endswith("-") and len(s) > 1 and s[-2].isupper() and t.split()[0].isupper():
            s = s[:-1] + t                              # all-caps opener: GO-/ING
        elif s.endswith(("\u0001", "-")) and t[:1].islower():
            s = s + "\u0002" + t                    # candidate join
        else:
            s = (s + " " + t) if s else t
    return s


def is_heading(b, body_size, margin, page_h):
    text = " ".join(t for _, t in b["lines"]).strip()
    words = text.split()
    if len(words) <= 14 and not re.search(r"[.?!”\"’:]$", text) and len(b["lines"]) <= 2:
        return True
    if re.fullmatch(r"[\divxlc]+", text, re.I):
        return True
    return False


def extract_pages(path):
    doc = pymupdf.open(path)
    body_size, margin = body_stats(doc)
    pages = []
    for pno, page in enumerate(doc):
        H = page.rect.height
        paras = []
        dropcap = ""
        for b in page_blocks(page, body_size):
            text = " ".join(t for _, t in b["lines"])
            if b["y0"] < 52 or b["y1"] > H - 60 or b["x0"] < 20 or STAMP.search(text):
                continue                                   # header / footer / margin stamp
            if b["size"] < body_size - 0.8:
                continue                                   # notes, captions in smaller type
            if b["x0"] > margin + 8 and not re.match(r"\d+\.\s", text):
                continue                                   # indented block quotation
            if re.fullmatch(r"[A-Z]", text.strip()):
                dropcap = text.strip(); continue
            if is_heading(b, body_size, margin, H):
                continue
            # split on first-line indents inside the block
            if dropcap:
                b["lines"][0] = (b["lines"][0][0], dropcap + b["lines"][0][1]); dropcap = ""
            cur = []
            bx = min(x for x, _ in b["lines"])
            for x0, t in b["lines"]:
                if cur and x0 > bx + 5 and re.search(r"[.?!”\"’)]$", cur[-1][1]):
                    paras.append((join_lines(cur), True)); cur = []
                cur.append((x0, t))
            paras.append((join_lines(cur), False))
        pages.append({"page": pno, "paras": paras})
    return pages


def fix_caps(par, cap_forms):
    """Small-caps opener 'IN THE PREVIOUS CHAPTER WE SAW ...' -> normal case."""
    m = re.match(r"((?:[A-Z0-9’'\",.;:?!\-—]+\s+){3,})", par + " ")
    if not m or len(re.findall(r"[a-z]", m.group(1))) > 0:
        return par
    head = m.group(1).rstrip()
    out, start = [], True
    for w in head.split(" "):
        core = re.sub(r"[^A-Za-z’']", "", w)
        low = w.lower()
        if core.lower() == "i":
            low = re.sub("i", "I", low, count=1)
        elif core.lower() in cap_forms:
            low = low.replace(core.lower(), cap_forms[core.lower()], 1)
        elif start:
            low = re.sub(r"[a-z]", lambda m_: m_.group().upper(), low, count=1)
        start = bool(re.search(r"[.?!]$", w))
        out.append(low)
    return " ".join(out) + par[len(head):]


def build(name, glob_pat, args):
    path = glob.glob(os.path.join(SRC, glob_pat))[0]
    pages = extract_pages(path)
    # assemble paragraphs across blocks and pages
    paras, owner = [], []          # owner: pdf page of each paragraph's start
    for pg in pages:
        for i, (t, indented) in enumerate(pg["paras"]):
            if not indented and paras and t[:1].islower():
                paras[-1] += ("\u0002" if paras[-1].endswith("-") else " ") + t   # continuation
            else:
                paras.append(t); owner.append(pg["page"])
    text = "\n\n".join(paras)
    # hyphen repair using the book's own vocabulary
    plain = re.sub(r"[A-Za-z’']*[\u0001-]?\u0002[a-z][A-Za-z’']*", " ", text)
    vocab = collections.Counter(re.findall(r"[a-z]+(?:-[a-z]+)*", plain.lower()))
    NUM = {"twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}

    def repair(m):
        a, sep, b = m.group(1), m.group(2), m.group(3)
        soft = "\u0001" in sep
        joined, hyph = (a + b).lower(), (a + "-" + b).lower()
        if a.lower() in NUM and b.lower() in {"one","two","three","four","five","six","seven","eight","nine"}:
            return a + "-" + b
        if soft or vocab[hyph] == 0 or vocab[joined] >= vocab[hyph]:
            return a + b
        return a + "-" + b
    text = re.sub(r"([A-Za-z’']+)([\u0001-]?\u0002)([a-z][A-Za-z’']*)", repair, text)
    text = text.replace("\u0001", "").replace("\u0002", "")
    caps = collections.Counter(re.findall(r"(?<=[a-z,] )([A-Z][a-z]+)\b", text))
    lows = collections.Counter(re.findall(r"\b([a-z]{3,})\b", text))
    cap_forms = {w.lower(): w for w, n in caps.items() if n >= 3 and lows[w.lower()] < n and len(w) >= 4}
    cap_forms.update({"god": "God", "jesus": "Jesus", "christ": "Christ"})
    paras = [fix_caps(p, cap_forms) for p in text.split("\n\n")]
    paras = [re.sub(r"\s+", " ", p).strip() for p in paras]
    # endnote markers glued to the end of words or punctuation: "...miscalculation.4"
    paras = [re.sub(r"(?<![\d],)(?<=[.?!,;:”’\")])\d{1,3}(?=\s|$)|(?<=[a-z]{3})\d{1,3}(?=[\s.,;:]|$)", "", p) for p in paras]
    keep = [(p, o) for p, o in zip(paras, owner) if len(p.split()) >= 8]   # drop stray fragments
    paras, owner = [k[0] for k in keep], [k[1] for k in keep]
    json.dump(owner, open(os.path.join(OUT, "books", f"{name}.pages.json"), "w"))
    os.makedirs(os.path.join(OUT, "books"), exist_ok=True)
    with open(os.path.join(OUT, "books", f"{name}.txt"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(paras) + "\n")
    print(f"{name}: {len(paras)} paragraphs, {sum(len(p.split()) for p in paras)} words  <- {os.path.basename(path)[:50]}")


def review(only, per_book=5, seed=7):
    """review/index.html: for each book, 5 random pages, PDF image on the left, extracted text right."""
    import base64, html, random
    rng = random.Random(seed)
    os.makedirs(os.path.join(OUT, "review"), exist_ok=True)
    parts = ["<meta charset=utf-8><style>body{font:14px system-ui;margin:20px}.row{display:flex;gap:20px;"
             "margin-bottom:30px;border-top:2px solid #444;padding-top:10px}.row>div{flex:1}img{width:100%}"
             "pre{white-space:pre-wrap;font:14px/1.45 Georgia,serif}</style><h1>Extraction review</h1>"]
    for name, (g, _) in BOOKS.items():
        if only and name not in only:
            continue
        path = glob.glob(os.path.join(SRC, g))[0]
        doc = pymupdf.open(path)
        owner = json.load(open(os.path.join(OUT, "books", f"{name}.pages.json")))
        paras = open(os.path.join(OUT, "books", f"{name}.txt"), encoding="utf-8").read().strip().split("\n\n")
        by = collections.defaultdict(list)
        for p, o in zip(paras, owner):
            by[o].append(p)
        pick = sorted(rng.sample([k for k in by if len(by[k]) >= 2], per_book))
        parts.append(f"<h2>{name} &nbsp; <small>{os.path.basename(path)[:60]}</small></h2>")
        for pno in pick:
            png = doc[pno].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4)).tobytes("png")
            parts.append(f"<div class=row><div><b>PDF page {pno + 1}</b><br><img src='data:image/png;base64,"
                         f"{base64.b64encode(png).decode()}'></div><div><b>Extracted (paragraphs starting on this page)"
                         f"</b><pre>{html.escape(chr(10).join(by[pno]).replace(chr(10), chr(10) * 2))}</pre></div></div>")
    out = os.path.join(OUT, "review", "index.html")
    open(out, "w", encoding="utf-8").write("".join(parts))
    print("wrote", out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["extract", "review"])
    p.add_argument("only", nargs="*")
    a = p.parse_args()
    if a.cmd == "review":
        return review(a.only)
    for name, (g, _) in BOOKS.items():
        if not a.only or name in a.only:
            build(name, g, a)


if __name__ == "__main__":
    main()
