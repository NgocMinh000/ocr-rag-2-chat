"""Giai đoạn 2: tải 160 ảnh VI của MDPBench public, GIỮ NGUYÊN bytes gốc (không thu nhỏ, không mã hoá lại).

Ghim commit dataset; ghi data/raw/SHA256SUMS. .venv/bin/python -I scripts/fetch_mdpbench_vi.py
"""
import concurrent.futures as cf, hashlib, pathlib, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
COMMIT = "252df132fe1b418dbd5830515ef4b5a06fa7164f"
URL = "https://huggingface.co/datasets/Delores-Lin/MDPBench/resolve/{c}/MDPBench_img_public/{n}"
out = ROOT / "data/raw"; out.mkdir(parents=True, exist_ok=True)
names = [l.split("\t")[0] for l in (ROOT / "testset/manifest.tsv").read_text().splitlines()[1:]]


def get(name):
    target = out / name
    if not target.exists():
        data = urllib.request.urlopen(URL.format(c=COMMIT, n=name), timeout=180).read()
        tmp = target.with_suffix(target.suffix + ".part"); tmp.write_bytes(data); tmp.rename(target)
    return name, hashlib.sha256(target.read_bytes()).hexdigest()


with cf.ThreadPoolExecutor(6) as ex:
    sums = sorted(ex.map(get, names))
(out / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in sums))
print(len(sums), "images, commit", COMMIT)
