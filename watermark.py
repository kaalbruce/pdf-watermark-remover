"""Watermark detection and removal for PDFs.

One content-stream walker is shared by detection and removal, so whatever the
preview shows is exactly what gets deleted. Each drawn object gets a "key";
keys that repeat across pages (and look like watermarks) become candidates.
"""
import hashlib
import io
import math
import re
from collections import defaultdict

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageFilter

KEYWORDS = re.compile(
    r"confidential|draft|sample|watermark|do not|copy|preview|trial|evaluation|"
    r"demo|private|scanned|camscanner|www\.|https?:|\.com|©|copyright", re.I)

TOKEN = re.compile(
    rb"(?P<nums>(?:[+-]?(?:\d+\.?\d*|\.\d+)[\x00\t\n\f\r ]+)+)"
    rb"|(?P<ws>[\x00\t\n\f\r ]+)|(?P<comment>%[^\r\n]*)|(?P<dict><<|>>)"
    rb"|(?P<hex><[^<>]*>)|(?P<arr>[\[\]{}])|(?P<str>\()"
    rb"|(?P<name>/[^\x00\t\n\f\r ()<>\[\]{}/%]*)"
    rb"|(?P<word>[^\x00\t\n\f\r ()<>\[\]{}/%]+)|(?P<other>.)", re.S)
STRING_PART = re.compile(rb"\\.|[()]", re.S)
NUMBER = re.compile(rb"^[+-]?(\d+\.?\d*|\.\d+)$")
INLINE_END = re.compile(rb"[\x00\t\n\f\r ]EI(?=[\x00\t\n\f\r ]|$)")
PAINT = {b"S", b"s", b"f", b"F", b"f*", b"B", b"B*", b"b", b"b*"}
IDENTITY = fitz.Matrix(1, 0, 0, 1, 0, 0)


def operations(data):
    """Yield (operator, operands, start, end) for a content stream."""
    pos, size = 0, len(data)
    operands, start = [], None
    while pos < size:
        m = TOKEN.match(data, pos)
        kind, begin, pos = m.lastgroup, pos, m.end()
        if kind in ("ws", "comment"):
            continue
        if start is None:
            start = begin
        if kind == "nums":
            operands += m.group().split()
            continue
        if kind == "str":
            depth = 1
            while depth:
                part = STRING_PART.search(data, pos)
                if not part:
                    pos = size
                    break
                pos = part.end()
                depth += {b"(": 1, b")": -1}.get(part.group(), 0)
            operands.append(data[begin:pos])
            continue
        token = m.group()
        if kind != "word" or NUMBER.match(token) or token in (b"true", b"false", b"null"):
            operands.append(token)
            continue
        if token == b"ID":  # skip binary inline-image data
            end = INLINE_END.search(data, pos)
            pos = end.end() if end else size
        yield token, operands, start, pos
        operands, start = [], None


def numbers(operands, count):
    try:
        return [float(x) for x in operands[-count:]] if len(operands) >= count else None
    except ValueError:
        return None


def digest(*parts):
    return hashlib.md5(b"|".join(parts)).hexdigest()[:16]


class Item:
    """One removable thing found on a page."""

    def __init__(self, key, kind, owner, start, end, rect, **info):
        self.key, self.kind, self.owner = key, kind, owner
        self.start, self.end, self.rect = start, end, rect
        self.info = info
        self.replacement = b""


class Walker:
    def __init__(self, doc, repeated_forms=frozenset(), cache=None):
        self.doc = doc
        self.repeated_forms = repeated_forms
        self.cache = {} if cache is None else cache

    def xobject_digest(self, xref):
        if xref not in self.cache:
            self.cache[xref] = ""  # guards against self-referencing forms
            parts = [self.doc.xref_stream_raw(xref) or b""]
            if self.doc.xref_get_key(xref, "Subtype")[1] == "/Form":
                # Wrappers can have identical code but draw different things,
                # so what they draw is part of their identity.
                for op, args, _, _ in operations(self.doc.xref_stream(xref) or b""):
                    if op == b"Do" and args:
                        name = args[-1][1:].decode("latin-1")
                        ref = self.resource(xref, "XObject/" + name)
                        if ref:
                            parts.append(self.xobject_digest(int(ref.split()[0])).encode())
            self.cache[xref] = digest(*parts)
        return self.cache[xref]

    def resource(self, owner, path):
        try:
            kind, value = self.doc.xref_get_key(owner, "Resources/" + path)
        except Exception:
            return None
        return None if kind == "null" else value

    def walk(self, page):
        """Return (items, streams) where streams maps owner xref -> bytes."""
        self.page = page
        self.to_page = page.transformation_matrix
        self.names = {}
        self.images = {}
        for info in page.get_images(full=True):
            self.names[(info[9], info[7])] = ("image", info[0])
            self.images[info[0]] = bool(info[1])  # has soft mask
        for xref, name, invoker, _ in page.get_xobjects():
            self.names[(invoker, name)] = ("form", xref)
        self.trace = {}
        for span in page.get_texttrace():
            for i, char in enumerate(span["chars"]):
                x, y = char[2]
                self.trace.setdefault((round(x), round(y)), (span, i))
        self.items, self.streams = [], {}
        self._stream(0, page.read_contents(), IDENTITY, set())
        for annot in page.annots() or []:
            kind = annot.type[1]
            if kind in ("Watermark", "Stamp"):
                r = annot.rect
                key = "annot:" + digest(kind.encode(), repr([round(v) for v in r]).encode(),
                                        annot.info.get("content", "").encode())
                self.items.append(Item(key, "annotation", None, annot.xref, 0, r, subtype=kind))
        return self.items, self.streams

    def _find_span(self, point):
        x, y = round(point.x), round(point.y)
        for dx in (0, -1, 1):
            for dy in (0, -1, 1):
                if (x + dx, y + dy) in self.trace:
                    return self.trace[(x + dx, y + dy)]
        return None

    def _describe_form(self, item, xref, ctm, seen):
        """Copy the look of a repeated overlay's contents onto it, for scoring."""
        first = len(self.items)
        self._stream(xref, self.doc.xref_stream(xref) or b"", ctm, seen | {xref})
        inner = self.items[first:]
        del self.items[first:]
        if not inner:
            return
        item.rect = fitz.Rect(inner[0].rect)
        for other in inner:
            item.rect |= other.rect
        texts = [i for i in inner if i.info.get("text")]
        if texts:
            main = max(texts, key=lambda i: i.info.get("size", 0))
            for field in ("text", "angle", "size", "color"):
                if field in main.info:
                    item.info[field] = main.info[field]
        item.info["alpha"] = min([item.info["alpha"]] + [i.info.get("alpha", 1) for i in inner])

    def _stream(self, owner, data, base, seen):
        self.streams[owner] = data
        res_owner = owner or self.page.xref
        ctm, alpha, stack = base, 1.0, []
        tm = line = IDENTITY
        leading = 0.0
        run = None          # text shown since the last positioning operator
        marks = []          # marked-content stack
        blocks = []         # q ... Q blocks
        points = []         # path points of the current block
        final = ctm * self.to_page

        def place(x, y):
            a, b, c, d, e, f = final
            points.append((x * a + y * c + e, x * b + y * d + f))

        def close_run():
            nonlocal run
            if run and run["span"]:
                span, i = run["span"]
                text = "".join(chr(c[0]) for c in span["chars"][i:]).strip()
                font = span["font"].split("+")[-1]
                angle = round(math.degrees(math.atan2(-span["dir"][1], span["dir"][0])))
                size = round(span["size"])
                key = "text:" + digest(font.encode(), str((size, angle)).encode(),
                                       *[s[1] for s in run["ops"]])
                first = None
                for start, raw, replacement, end in run["ops"]:
                    item = Item(key, "text", owner, start, end, fitz.Rect(span["bbox"]),
                                text=text, angle=angle, size=size,
                                color=span["color"], alpha=span["opacity"])
                    item.replacement = replacement
                    item.info["primary"] = first is None
                    first = item
                    self.items.append(item)
            run = None

        for op, args, start, end in operations(data):
            if op == b"q":
                stack.append((ctm, alpha))
                blocks.append({"start": start, "ctm": ctm, "painted": False,
                               "plain": True, "first_point": len(points), "alpha": alpha})
            elif op == b"Q":
                if stack:
                    ctm, alpha = stack.pop()
                    final = ctm * self.to_page
                if blocks:
                    b = blocks.pop()
                    pts = points[b["first_point"]:]
                    if b["painted"] and b["plain"] and pts and end - b["start"] > 200:
                        body = b" ".join(data[b["start"]:end].split())
                        key = "path:" + digest(body, repr([round(v, 1) for v in b["ctm"]]).encode())
                        xs, ys = zip(*pts)
                        rect = fitz.Rect(min(xs), min(ys), max(xs), max(ys))
                        self.items.append(Item(key, "graphic", owner, b["start"], end, rect,
                                               alpha=b["alpha"]))
                    if blocks:  # only innermost drawing blocks are candidates
                        blocks[-1]["plain"] = False
            elif op == b"cm":
                v = numbers(args, 6)
                if v:
                    ctm = fitz.Matrix(*v) * ctm
                    final = ctm * self.to_page
            elif op == b"gs" and args:
                name = args[-1][1:].decode("latin-1")
                value = self.resource(res_owner, f"ExtGState/{name}/ca")
                if value:
                    alpha = float(value)
                    for b in blocks:
                        b["alpha"] = min(b["alpha"], alpha)
            elif op in (b"m", b"l", b"c", b"v", b"y"):
                for i in range(0, len(args) - 1, 2):
                    v = numbers(args[i:i + 2], 2)
                    if v:
                        place(*v)
            elif op == b"re":
                v = numbers(args, 4)
                if v:
                    x, y, w, h = v
                    for p in ((x, y), (x + w, y + h), (x + w, y), (x, y + h)):
                        place(*p)
            elif op in PAINT:
                if blocks:
                    blocks[-1]["painted"] = True
            elif op == b"BT":
                tm = line = IDENTITY
                for b in blocks:
                    b["plain"] = False
            elif op == b"ET":
                close_run()
            elif op == b"TL":
                v = numbers(args, 1)
                leading = v[0] if v else leading
            elif op == b"Tm":
                v = numbers(args, 6)
                if v:
                    close_run()
                    tm = line = fitz.Matrix(*v)
            elif op in (b"Td", b"TD"):
                v = numbers(args, 2)
                if v:
                    close_run()
                    if op == b"TD":
                        leading = -v[1]
                    tm = line = fitz.Matrix(1, 0, 0, 1, v[0], v[1]) * line
            elif op in (b"T*", b"Tj", b"TJ", b"'", b'"'):
                if op in (b"T*", b"'", b'"'):
                    close_run()
                    tm = line = fitz.Matrix(1, 0, 0, 1, 0, -leading) * line
                if op != b"T*":
                    if run is None:
                        origin = fitz.Point(0, 0) * tm * ctm * self.to_page
                        run = {"span": self._find_span(origin), "ops": []}
                    if op in (b"Tj", b"TJ"):
                        raw = b"".join(a for a in args if a[:1] in (b"(", b"<"))
                        run["ops"].append((start, raw, b"", end))
                    else:  # ' and " also move to the next line: keep that move
                        run["ops"].append((start, args[-1] if args else b"", b" T* ", end))
            elif op in (b"BMC", b"BDC"):
                raw = data[start:end]
                is_mark = b"/Watermark" in raw
                if not is_mark and args and args[0] == b"/OC" and len(args) > 1:
                    name = args[1][1:].decode("latin-1")
                    label = self.resource(res_owner, f"Properties/{name}/Name") or ""
                    is_mark = "watermark" in label.lower()
                marks.append((start, is_mark, len(points), len(self.items)))
            elif op == b"EMC" and marks:
                close_run()
                mstart, is_mark, first_point, first_item = marks.pop()
                if is_mark:
                    rect = fitz.Rect()
                    for inner in self.items[first_item:]:
                        rect |= inner.rect
                    for p in points[first_point:]:
                        rect |= fitz.Rect(p[0], p[1], p[0] + 1, p[1] + 1)
                    del self.items[first_item:]
                    self.items.append(Item("tagged:watermark", "tagged", owner, mstart, end,
                                           rect if not rect.is_empty else self.page.rect))
            elif op == b"Do" and args:
                for b in blocks:
                    b["plain"] = False
                found = self.names.get((owner, args[-1][1:].decode("latin-1")))
                if not found:
                    continue
                kind, xref = found
                if kind == "image":
                    rect = (fitz.Rect(0, 0, 1, 1) * ctm) * self.to_page
                    self.items.append(Item("image:" + self.xobject_digest(xref), "image", owner,
                                           start, end, rect, alpha=alpha, xref=xref,
                                           smask=self.images.get(xref, False)))
                elif xref not in seen:
                    bbox = self.doc.xref_get_key(xref, "BBox")[1].strip("[]").split()
                    matrix = self.doc.xref_get_key(xref, "Matrix")
                    local = IDENTITY
                    if matrix[0] == "array":
                        local = fitz.Matrix(*[float(v) for v in matrix[1].strip("[]").split()])
                    inner_ctm = local * ctm
                    key = "form:" + self.xobject_digest(xref)
                    if len(bbox) == 4:
                        rect = (fitz.Rect([float(v) for v in bbox]) * inner_ctm) * self.to_page
                        item = Item(key, "form", owner, start, end, rect, alpha=alpha)
                        self.items.append(item)
                        if key in self.repeated_forms:
                            self._describe_form(item, xref, inner_ctm, seen)
                    # A form used on one page only may be that page's real content: look inside.
                    small = len(bbox) == 4 and abs(rect.get_area()) < 0.1 * self.page.rect.get_area()
                    if key not in self.repeated_forms and not small:
                        self._stream(xref, self.doc.xref_stream(xref) or b"", inner_ctm, seen | {xref})
        close_run()


def repeat_threshold(pages):
    return 1 if pages == 1 else max(2, math.ceil(pages * 0.6))


def score(group, pages, page_rect_of):
    """Rate how watermark-like a repeated item is. Returns (score, reasons)."""
    item = group["sample"]
    kind, info = item.kind, item.info
    if kind == "tagged":
        return 100, ["tagged as a watermark inside the PDF"]
    if kind == "annotation" and info["subtype"] == "Watermark":
        return 100, ["watermark annotation"]
    page = page_rect_of
    rect = item.rect & page
    cover = abs(rect.get_area()) / max(page.get_area(), 1)
    coverage = len(group["pages"]) / pages
    total, reasons = 30 * coverage, [f"on {len(group['pages'])} of {pages} pages"]
    signals = 0

    def add(points, why):
        nonlocal total, signals
        total += points
        signals += 1
        reasons.append(why)

    if info.get("angle", 0) % 90:
        add(40, f"rotated {info['angle']}°")
    if info.get("alpha", 1) < 0.85:
        add(35, "semi-transparent")
    if "color" in info:
        if sum(info["color"]) / len(info["color"]) > 0.55:
            add(20, "light colour")
        if info.get("size", 0) >= 30:
            add(15, "large text")
        if KEYWORDS.search(info.get("text", "")):
            add(30, "typical watermark wording")
    if kind == "image" and info.get("smask"):
        add(20, "has transparency mask")
    centre = fitz.Point((page.x0 + page.x1) / 2, (page.y0 + page.y1) / 2)
    if cover > 0.9 and kind == "image":
        total -= 40
        reasons.append("fills the whole page (may be a background)")
    elif rect.contains(centre) and cover > 0.03 and (kind != "text" or signals):
        add(20, "covers the page centre")
    in_margin = rect.y1 < page.y0 + page.height * 0.1 or rect.y0 > page.y1 - page.height * 0.1
    if in_margin and kind == "text" and not signals:
        total -= 15
        reasons.append("looks like a header or footer")
    if pages == 1 and not signals:
        total = 0
    return max(0, min(100, round(total))), reasons


def image_look(doc, xref):
    """(brightness, opacity), both 0-1, of an image's visible pixels."""
    try:
        pix = fitz.Pixmap(doc, xref)
        if pix.alpha or pix.n != 3:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        mode = "RGBA" if pix.alpha else "RGB"
        image = Image.frombytes(mode, (pix.width, pix.height), pix.samples).convert("RGB")
        image.thumbnail((200, 200))
        luma = np.asarray(image.convert("L"))
        opacity = 1.0
        smask = doc.xref_get_key(xref, "SMask")
        if smask[0] == "xref":
            mask = fitz.Pixmap(doc, int(smask[1].split()[0]))
            alpha = Image.frombytes("L", (mask.width, mask.height), mask.samples)
            alpha = np.asarray(alpha.resize(image.size))
            luma = luma[alpha > 10]
            if luma.size:
                opacity = float(np.percentile(alpha[alpha > 10], 90)) / 255
        return (float(luma.mean()) / 255, opacity) if luma.size else None
    except Exception:
        return None


def detect(doc):
    """Scan the document. Returns a plan: candidates plus what removal needs."""
    pages = doc.page_count
    cache = {}
    probe = Walker(doc, cache=cache)
    form_pages = defaultdict(set)
    for page in doc:
        for xref, *_ in page.get_xobjects():
            form_pages["form:" + probe.xobject_digest(xref)].add(page.number)
    repeated = frozenset(k for k, v in form_pages.items()
                         if len(v) >= max(2, repeat_threshold(pages)))

    walker = Walker(doc, repeated, cache)
    groups = {}
    full_page_scans = 0
    found = {}
    for page in doc:
        items, _ = walker.walk(page)
        unrotated = page.rect * page.derotation_matrix
        if any(i.kind == "image" and abs((i.rect & unrotated).get_area()) > 0.9 * unrotated.get_area()
               for i in items):
            full_page_scans += 1
        found[page.number] = [(i.key, i.kind, i.owner, i.start, i.end, i.replacement)
                              for i in items]
        for item in items:
            if not item.info.get("primary", True):
                continue
            g = groups.setdefault(item.key, {"sample": item, "pages": set(), "rects": {},
                                             "area": unrotated})
            g["pages"].add(page.number)
            g["rects"].setdefault(page.number, []).append(tuple(item.rect * page.rotation_matrix))

    candidates = []
    for key, g in groups.items():
        item = g["sample"]
        always = item.kind == "tagged" or item.info.get("subtype") == "Watermark"
        if not always and len(g["pages"]) < repeat_threshold(pages):
            continue
        if item.kind == "image":
            look = image_look(doc, item.info["xref"])
            if look:
                item.info["color"] = (look[0],)
                item.info["alpha"] = min(item.info["alpha"], look[1])
        value, reasons = score(g, pages, g["area"])
        if value < 35:
            continue
        words = item.info.get("text", "")[:80]
        label = {"text": f"Text: “{words}”", "image": "Repeated image",
                 "form": f"Repeated overlay: “{words}”" if words else "Repeated overlay", "graphic": "Repeated vector drawing",
                 "tagged": "Tagged watermark", "annotation": "Annotation"}[item.kind]
        candidates.append({"id": key, "kind": item.kind, "label": label, "score": value,
                           "reasons": reasons, "pages": len(g["pages"]), "rects": g["rects"],
                           "selected": value >= 65})
    candidates.sort(key=lambda c: -c["score"])
    candidates = candidates[:20]

    keys = {c["id"] for c in candidates}
    edits = {n: [e for e in entries if e[0] in keys] for n, entries in found.items()}
    plan = {"candidates": candidates, "edits": edits, "raster": None, "pages": pages}
    if full_page_scans >= 0.8 * pages and not any(c["selected"] for c in candidates):
        raster = detect_raster(doc)
        if raster:
            plan["raster"] = raster
            candidates.insert(0, raster.pop("candidate"))
    return plan


# ---------------------------------------------------------------- scanned pages

def detect_raster(doc):
    """Find a mark baked into scanned pages: faint pixels identical on most pages."""
    if doc.page_count < 3:
        return None
    step = max(1, doc.page_count // 10)
    stack, numbers_used, shape = [], [], None
    for number in range(0, doc.page_count, step):
        page = doc[number]
        zoom = 900 / max(page.rect.width, page.rect.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY)
        arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)
        shape = shape or arr.shape
        if arr.shape == shape:
            stack.append(arr)
            numbers_used.append(number)
    if len(stack) < 3:
        return None
    stack = np.stack(stack[:12])
    median = np.median(stack, axis=0)
    mask = ((stack < 240).mean(axis=0) >= 0.85) & (median > 110)
    img = Image.fromarray((mask * 255).astype(np.uint8))
    img = img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    mask = np.asarray(img) > 0
    if not 0.003 < mask.mean() < 0.4:
        return None
    level = float(np.percentile(median[mask], 5))  # darkest shade of the mark
    ys, xs = np.nonzero(mask)
    zoom = 900 / max(doc[0].rect.width, doc[0].rect.height)
    rect = (xs.min() / zoom, ys.min() / zoom, (xs.max() + 1) / zoom, (ys.max() + 1) / zoom)
    mask_img = img.filter(ImageFilter.MaxFilter(5))
    return {
        "mask": mask_img,
        "threshold": max(90, level - 25),
        "candidate": {
            "id": "raster", "kind": "scan", "label": "Faint mark inside the scanned images",
            "score": 80, "selected": True, "pages": doc.page_count,
            "reasons": ["same light pixels repeat across scanned pages"],
            "rects": {n: [rect] for n in range(doc.page_count)},
        },
    }


def clean_scan(doc, page, raster, done):
    """Whiten the mark in this page's full-page image; dark text is kept."""
    for info in page.get_image_info(xrefs=True):
        xref = info["xref"]
        if not xref or xref in done:
            continue
        if fitz.Rect(info["bbox"]).get_area() < 0.9 * (page.rect * page.derotation_matrix).get_area():
            continue
        pix = fitz.Pixmap(doc, xref)
        if pix.alpha or pix.n != 1:
            pix = fitz.Pixmap(fitz.csRGB, pix)
            if pix.alpha:
                pix = fitz.Pixmap(pix, 0)
        mode = "L" if pix.n == 1 else "RGB"
        image = Image.frombytes(mode, (pix.width, pix.height), pix.samples)
        # The mask was built in displayed orientation; turn it back to the image's.
        mask = raster["mask"].rotate(page.rotation, expand=True).resize(image.size, Image.BILINEAR)
        arr = np.array(image)
        luma = arr if mode == "L" else np.asarray(image.convert("L"))
        arr[(np.asarray(mask) > 127) & (luma > raster["threshold"])] = 255
        out = io.BytesIO()
        Image.fromarray(arr).save(out, "JPEG", quality=88)
        page.replace_image(xref, stream=out.getvalue())
        done.add(xref)


# ---------------------------------------------------------------- removal

def remove(doc, plan, selected, page_numbers=None):
    """Delete the selected candidates from doc (in place). Returns removal count."""
    selected = set(selected)
    numbers_ = range(doc.page_count) if page_numbers is None else page_numbers
    pages = [doc[n] for n in numbers_]
    # Read every stream before changing anything, since pages may share them.
    edits, streams, annots, contents = defaultdict(dict), {}, [], {}
    for page in pages:
        for key, kind, owner, start, end, replacement in plan["edits"].get(page.number, []):
            if key not in selected:
                continue
            if kind == "annotation":
                annots.append((page.number, start))
                continue
            target = owner or ("page", page.number)
            edits[target][(start, end)] = replacement
            if target not in streams:
                streams[target] = doc.xref_stream(owner) if owner else page.read_contents()

    count = len(annots)
    for owner, spans in edits.items():
        data, parts, last = streams[owner], [], 0
        for (start, end), replacement in sorted(spans.items()):
            if start < last:
                continue
            parts += [data[last:start], replacement or b" "]
            last = end
            count += 1
        parts.append(data[last:])
        new = b"".join(parts)
        if isinstance(owner, tuple):
            contents[owner[1]] = new
        else:
            doc.update_stream(owner, new)

    for number, data in contents.items():
        xref = doc.get_new_xref()
        doc.update_object(xref, "<<>>")
        doc.update_stream(xref, data)
        doc[number].set_contents(xref)

    for number, xref in annots:
        page = doc[number]
        for annot in page.annots() or []:
            if annot.xref == xref:
                page.delete_annot(annot)
                break

    if "raster" in selected and plan["raster"]:
        done = set()
        for page in pages:
            clean_scan(doc, page, plan["raster"], done)
        count += len(done)
    return count
