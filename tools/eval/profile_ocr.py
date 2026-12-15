#!/usr/bin/env python3
"""Đo thời gian từng bước OCR với model đã nạp sẵn (giống GPU worker của server).

Chạy từ thư mục gốc repo bằng .venv, KHÔNG chạy cùng lúc engine server / CLI khác trên GPU:

  OCR_ENGINE_BUNDLE=. OCR_ENGINE_DATA=data/runs/profile/engine-data \
  .venv/bin/python tools/eval/profile_ocr.py data/samples/viedoc/vi_* --passes 2 --out data/runs/profile/profile.json

Không sửa engine: chỉ bọc (monkeypatch) các hàm bằng bộ đếm thời gian trong process này.
Lượt 1 gồm cả thời gian model nạp lười (lazy) lần đầu dùng; lượt 2 là thời gian ổn định.
"""
from __future__ import annotations

import argparse
import functools
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

T: dict[str, float] = defaultdict(float)
N: dict[str, int] = defaultdict(int)
_depth: dict[str, int] = defaultdict(int)


def timed(label, fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        if _depth[label]:  # gọi lồng cùng nhãn: chỉ tính lớp ngoài
            return fn(*a, **k)
        _depth[label] += 1
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            _sync()
            T[label] += time.perf_counter() - t
            N[label] += 1
            _depth[label] -= 1
    return wrap


def _sync():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def patch(obj, name, label):
    setattr(obj, name, timed(label, getattr(obj, name)))


def install(engine):
    """Gắn bộ đếm SAU khi DocumentEngine đã cấu hình runtime và import MinerU."""
    from mineru_vietocr_engine import runtime
    from mineru.backend.pipeline import batch_analyze, pipeline_analyze
    from mineru.cli import common
    from mineru.model.ocr.vietocr_recognizer import VietOCRRecognizer
    from mineru.model.utils.tools.infer.predict_det import TextDetector
    from mineru.model.table.cls.paddle_table_cls import PaddleTableClsModel
    from mineru.model.table.cls.mineru_table_ori_cls import MineruTableOrientationClsModel
    from mineru.model.table.rec.slanet_plus.main import PaddleTableModel
    from mineru.model.table.rec.unet_table.main import UnetTableModel

    patch(runtime, "prepare_input", "1 xoay trang + nắn phẳng (CPU)")
    patch(pipeline_analyze, "load_images_from_pdf_doc", "2 render trang thành ảnh")
    patch(batch_analyze, "run_layout_inference", "3 layout (PP-DocLayout)")
    patch(batch_analyze, "run_mfr_inference", "4 nhận dạng công thức")
    patch(MineruTableOrientationClsModel, "batch_predict", "5 bảng: hướng bảng")
    patch(MineruTableOrientationClsModel, "predict", "5 bảng: hướng bảng")
    patch(PaddleTableClsModel, "batch_predict", "5 bảng: phân loại có/không kẻ")
    patch(PaddleTableModel, "batch_predict", "5 bảng: cấu trúc (không kẻ)")
    patch(UnetTableModel, "predict", "5 bảng: cấu trúc (có kẻ)")
    patch(TextDetector, "batch_predict", "6 phát hiện dòng chữ (det)")
    patch(TextDetector, "__call__", "6 phát hiện dòng chữ (det)")
    patch(VietOCRRecognizer, "__call__", "7 VietOCR nhận dạng dòng")
    patch(pipeline_analyze, "append_batch_results_to_middle_json", "8 dựng middle.json")
    patch(pipeline_analyze, "finalize_middle_json", "8 dựng middle.json")
    engine.do_parse = timed("· do_parse (tổng MinerU)", engine.do_parse)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--out", type=Path, default=Path("profile.json"))
    a = ap.parse_args()
    from mineru_vietocr_engine import runtime
    from mineru_vietocr_engine.settings import Settings
    import torch

    settings = Settings.from_env()
    settings.data.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    engine = runtime.DocumentEngine(settings)
    t_init = time.perf_counter() - t0
    install(engine)
    t0 = time.perf_counter()
    engine.warmup()
    t_warm = time.perf_counter() - t0
    print(f"khởi tạo engine {t_init:.1f}s, warm-up {t_warm:.1f}s", flush=True)

    results = []
    for p in range(1, a.passes + 1):
        for src in sorted(x for x in a.inputs if x.suffix.lower() in {".jpg", ".jpeg", ".png"}):
            T.clear(); N.clear()
            torch.cuda.reset_peak_memory_stats()
            dest = settings.data / "out" / f"pass{p}" / src.stem
            shutil.rmtree(dest, ignore_errors=True)
            t = time.perf_counter()
            engine.process(src, dest, parse_method="ocr")
            total = time.perf_counter() - t
            steps = {k: round(v, 2) for k, v in sorted(T.items())}
            known = sum(v for k, v in T.items() if not k.startswith("·"))
            row = dict(passNo=p, page=src.stem, total=round(total, 2), steps=steps,
                       calls=dict(N), other=round(total - known, 2),
                       peakGpuMB=round(torch.cuda.max_memory_allocated() / 2**20))
            results.append(row)
            print(f"lượt {p} {src.stem:24s} {total:6.1f}s  " +
                  "  ".join(f"{k.split(' ', 1)[1][:14]}={v:.1f}" for k, v in steps.items()), flush=True)
    a.out.write_text(json.dumps(dict(init=round(t_init, 1), warmup=round(t_warm, 1), runs=results),
                                ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
