#!/usr/bin/env python3
"""Đo chất lượng tìm kiếm qua API /v1/search của server đang chạy (đúng đường đi thật: embed truy vấn trên CPU).

  .venv/bin/python tools/eval/eval_retrieval.py --queries data/eval/queries.jsonl \
      [--url http://127.0.0.1:8780] [--modes hybrid,dense,sparse] [--out data/eval/report.json]

Mỗi dòng queries.jsonl: {"id", "type", "query", "relevant": [{"document_id", "contains"}]}. Một kết quả là đúng
khi cùng document_id và text chứa chuỗi "contains" (sau clean_text), nên không phụ thuộc unitId khi chunk lại.
- hit@k: tỷ lệ câu có ít nhất một kết quả đúng trong top k.
- recall@5: trung bình tỷ lệ mục "relevant" của từng câu được tìm thấy trong top 5.
- MRR@10: trung bình 1/hạng của kết quả đúng đầu tiên (0 nếu không có trong top 10).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

from ocr_chunking.normalize import clean_text


def matches(hit: dict, spec: dict) -> bool:
    return hit["document_id"] == spec["document_id"] and clean_text(spec["contains"]) in clean_text(hit["text"])


def evaluate(client: httpx.Client, queries: list[dict], mode: str, limit: int = 10) -> dict:
    rows, latencies = [], []
    for q in queries:
        started = time.monotonic()
        response = client.post("/v1/search", json={"query": q["query"], "limit": limit, "mode": mode})
        response.raise_for_status()
        latencies.append((time.monotonic() - started) * 1000)
        hits = response.json()["results"]
        ranks = [i + 1 for i, hit in enumerate(hits) if any(matches(hit, s) for s in q["relevant"])]
        found5 = sum(any(matches(h, s) for h in hits[:5]) for s in q["relevant"])
        rows.append({"id": q["id"], "type": q.get("type"), "first_rank": ranks[0] if ranks else None,
                     "recall5": found5 / len(q["relevant"]),
                     "top1": f"{hits[0]['document_id']}: {hits[0]['text'][:80]}" if hits else None})

    def summary(subset):
        n = len(subset) or 1
        return {"queries": len(subset),
                "hit@1": round(sum(r["first_rank"] == 1 for r in subset) / n, 3),
                "hit@5": round(sum(bool(r["first_rank"]) and r["first_rank"] <= 5 for r in subset) / n, 3),
                "recall@5": round(sum(r["recall5"] for r in subset) / n, 3),
                "mrr@10": round(sum(1 / r["first_rank"] for r in subset if r["first_rank"]) / n, 3)}

    return {"mode": mode, **summary(rows),
            "by_type": {t: summary([r for r in rows if r["type"] == t]) for t in sorted({r["type"] for r in rows})},
            "latency_ms": {"median": round(statistics.median(latencies), 1), "max": round(max(latencies), 1)},
            "misses": [r for r in rows if not r["first_rank"] or r["first_rank"] > 5]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8780")
    parser.add_argument("--modes", default="hybrid,dense,sparse")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    queries = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]
    with httpx.Client(base_url=args.url, timeout=120) as client:
        client.post("/v1/search", json={"query": "khởi động", "limit": 1}).raise_for_status()  # nạp model trước khi đo
        report = [evaluate(client, queries, mode) for mode in args.modes.split(",")]
    print(f"{'mode':8} {'hit@1':>6} {'hit@5':>6} {'rec@5':>6} {'MRR':>6} {'ms':>6}")
    for r in report:
        print(f"{r['mode']:8} {r['hit@1']:6.3f} {r['hit@5']:6.3f} {r['recall@5']:6.3f} {r['mrr@10']:6.3f} {r['latency_ms']['median']:6.0f}")
        for t, s in r["by_type"].items():
            print(f"  {t:10} hit@5={s['hit@5']:.3f} MRR={s['mrr@10']:.3f} (n={s['queries']})")
        for miss in r["misses"]:
            print(f"  trượt {miss['id']} (hạng {miss['first_rank']}): top1 = {miss['top1']}")
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
