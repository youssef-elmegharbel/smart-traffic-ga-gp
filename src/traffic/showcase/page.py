"""Assemble the showcase page: one HTML file with its style, scripts and data inside."""
import base64
import gzip
import json
from pathlib import Path

STATIC = Path(__file__).parent / "static"
SCRIPTS = ("draw.js", "tabs.js", "app.js")


def pack(value) -> str:
    """JSON, gzipped and base64 encoded; the page unpacks it with DecompressionStream."""
    raw = json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode("ascii")


def unpack(text: str):
    return json.loads(gzip.decompress(base64.b64decode(text)))


def build_page(data: dict) -> str:
    read = lambda name: (STATIC / name).read_text(encoding="utf-8")
    page = read("page.html")
    page = page.replace("{{style}}", read("style.css"))
    page = page.replace("{{scripts}}", "\n".join(read(name) for name in SCRIPTS))
    # "<" only occurs inside JSON strings, so escaping it keeps the data from closing its tag
    embedded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return page.replace("{{data}}", embedded)
