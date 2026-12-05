import gzip
import importlib.util
import io
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "download_data", Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
)


def load():
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_zip(name, payload):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, payload)
    return buf.getvalue()


def test_extracts_plain_or_gzipped_csv(tmp_path):
    mod = load()
    for name, payload in [("a.csv", b"x,y\n1,2\n"), ("a.csv.gz", gzip.compress(b"x,y\n1,2\n"))]:
        out = tmp_path / name / "data.csv"
        mod.extract_csv(make_zip(name, payload), out)
        assert out.read_bytes() == b"x,y\n1,2\n"
