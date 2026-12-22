# ClearPage: PDF Watermark Remover

A local Flask app that detects watermarks in a PDF, shows you what it is going
to remove, and downloads a cleaned copy. No cloud service, no API keys: your
file never leaves your computer.

![ClearPage showing a detected watermark beside the cleaned page](docs/screenshot.png)

## Features

- Automatic detection with a confidence score and the reasons behind it
- Side-by-side preview before anything is removed
- Removes the watermark's drawing commands, so the rest of the page is not re-rendered
- Handles:
  - text watermarks (diagonal, faint, semi-transparent, "DRAFT" style)
  - repeated images, logos and overlay stamps
  - PDF-tagged watermarks and watermark annotations
  - repeated vector drawings
  - faint marks baked into scanned pages (3 pages or more)

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/kaalbruce/pdf-watermark-remover.git
cd pdf-watermark-remover
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>.

## How it works

1. **Parse** each page's content stream and track where every text run, image,
   overlay and drawing lands.
2. **Fingerprint** each object, then group objects that repeat on 60% of pages or more.
3. **Score** each group using rotation, transparency, colour, size, wording and position.
4. **Remove** the selected groups by cutting their commands out of the stream.

For scanned PDFs, sample pages are stacked and light pixels that stay in the
same place are treated as the watermark.

This is a rule-based approach; it uses no machine learning model.

| File | Role |
|---|---|
| `app.py` | Web server and API |
| `watermark.py` | Detection and removal |
| `templates/index.html` | User interface |

## Performance

On a 341-page, 72 MB book (one laptop, single process): about 40 seconds to scan
and about 12 seconds to remove. Small documents take a few seconds or less.

## Limitations

- Password-protected files must be unlocked first.
- A mark that differs on every page is not detected.
- Scanned-page cleanup can also whiten very faint content under the mark.
- This is **not a redaction tool**. Removed image data may remain inside the file.
- Uploads are held in memory for up to an hour. The server listens on localhost
  only and has no authentication, so do not expose it to a network.

## Responsible use

Only remove watermarks from documents you own or have permission to edit.
Watermarks often mark ownership or confidentiality; removing them does not give
you any rights to the content.

## License

[GNU AGPL-3.0](LICENSE). The app is built on
[PyMuPDF](https://github.com/pymupdf/PyMuPDF), which is also AGPL-licensed.
