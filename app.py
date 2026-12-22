"""Flask PDF watermark remover. Run: python app.py"""
import io
import threading
import time
import uuid

import fitz
from flask import Flask, abort, jsonify, render_template, request, send_file

import watermark

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100 MB

JOBS = {}                  # id -> {data, plan, name, used}; kept in memory only
LOCK = threading.Lock()    # PyMuPDF is not thread-safe
TTL = 60 * 60
MAX_JOBS = 10


def error(message, status=400):
    return jsonify(error=message), status


def get_job(job_id):
    job = JOBS.get(job_id)
    if not job:
        abort(404, "This upload has expired. Please upload the PDF again.")
    job["used"] = time.time()
    return job


def prune():
    for key in [k for k, j in JOBS.items() if time.time() - j["used"] > TTL]:
        del JOBS[key]
    while len(JOBS) >= MAX_JOBS:
        del JOBS[min(JOBS, key=lambda k: JOBS[k]["used"])]


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/upload")
def upload():
    file = request.files.get("pdf")
    if not file or not file.filename:
        return error("Choose a PDF file.")
    data = file.read()
    started = time.time()
    with LOCK:
        try:
            doc = fitz.open(stream=data, filetype="pdf")
            if doc.needs_pass:
                return error("This PDF is password protected. Unlock it first.")
            if not doc.page_count:
                return error("This PDF has no pages.")
            plan = watermark.detect(doc)
        except Exception:
            app.logger.exception("scan failed")
            return error("Could not read this file. Is it a valid PDF?")
        prune()
        job_id = uuid.uuid4().hex
        JOBS[job_id] = {"data": data, "plan": plan, "name": file.filename, "used": time.time()}
    public = [{k: v for k, v in c.items() if k != "rects"}
              | {"example_page": min(c["rects"])} for c in plan["candidates"]]
    return jsonify(id=job_id, pages=plan["pages"], candidates=public,
                   seconds=round(time.time() - started, 2))


@app.get("/api/preview/<job_id>/<int:number>")
def preview(job_id, number):
    """PNG of a page: mode=before highlights the matches, mode=after shows the result."""
    selected = request.args.getlist("sel")
    with LOCK:
        job = get_job(job_id)
        plan = job["plan"]
        if number >= plan["pages"]:
            abort(404)
        doc = fitz.open(stream=job["data"], filetype="pdf")
        if request.args.get("mode") == "after":
            watermark.remove(doc, plan, selected, [number])
            page = doc[number]
        else:
            page = doc[number]
            shape_rects = [r for c in plan["candidates"] if c["id"] in selected
                           for r in c["rects"].get(number, [])]
            for rect in shape_rects:
                box = (fitz.Rect(rect) & page.rect) * page.derotation_matrix
                if not box.is_empty:
                    annot = page.add_rect_annot(box)
                    annot.set_colors(stroke=(0.9, 0.1, 0.1), fill=(1, 0.2, 0.2))
                    annot.set_border(width=1.5)
                    annot.update(opacity=0.3)
        zoom = min(2.0, 900 / max(page.rect.width, page.rect.height))
        png = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom)).tobytes("png")
    return send_file(io.BytesIO(png), mimetype="image/png")


@app.post("/api/remove/<job_id>")
def remove(job_id):
    selected = (request.get_json(silent=True) or {}).get("selected", [])
    if not selected:
        return error("Select at least one watermark.")
    with LOCK:
        job = get_job(job_id)
        doc = fitz.open(stream=job["data"], filetype="pdf")
        if not watermark.remove(doc, job["plan"], selected):
            return error("Nothing was removed.")
        job["output"] = doc.tobytes(garbage=1, deflate=True)
    # Reply with a link rather than the file: download managers such as IDM
    # intercept file responses to scripts, but handle a normal GET download fine.
    return jsonify(url=f"/api/download/{job_id}")


@app.get("/api/download/<job_id>")
def download(job_id):
    job = get_job(job_id)
    if "output" not in job:
        abort(404, "Nothing to download yet.")
    name = job["name"].rsplit(".", 1)[0] + "_clean.pdf"
    return send_file(io.BytesIO(job["output"]), mimetype="application/pdf",
                     as_attachment=True, download_name=name)


@app.errorhandler(404)
def not_found(e):
    return error(e.description, 404)


@app.errorhandler(413)
def too_large(_):
    return error("File is larger than 100 MB.", 413)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, threaded=True)
