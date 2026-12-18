#!/usr/bin/env python3
"""Đo chất lượng tìm kiếm qua API của service đang chạy (đúng đường đi thật: embed câu hỏi trên CPU).

  # Service 1 (/v1/search): so các mode, không rerank
  .venv/bin/python tools/eval/eval_retrieval.py --queries data/eval/queries.jsonl --target ocr \\
      [--url http://127.0.0.1:8780] [--modes hybrid,dense,sparse] [--out data/eval/report.json]
  # qa (/v1/retrieve): hybrid có/không rerank, phân bố điểm rerank để chọn ngưỡng
  .venv/bin/python tools/eval/eval_retrieval.py --queries data/eval/queries.jsonl --target qa \\
      [--url http://127.0.0.1:8782] [--modes hybrid,hybrid+rerank] [--out data/eval/report-qa.json]

Mỗi dòng queries.jsonl: {"id", "type", "query", "relevant": [{"document_id", "contains"}], "answerable"?}.
Một kết quả là đúng khi cùng document_id và text chứa chuỗi "contains" (sau clean_text), nên không phụ thuộc unitId
khi chunk lại. Câu "answerable": false (ngoài phạm vi kho) không tính vào hit/MRR; chỉ dùng điểm rerank cao nhất.
- hit@k: tỷ lệ câu có ít nhất một kết quả đúng trong top k.
- recall@5: trung bình tỷ lệ mục "relevant" của từng câu được tìm thấy trong top 5.
- MRR@10: trung bình 1/hạng của kết quả đúng đầu tiên (0 nếu không có trong top 10).
- Ngưỡng (khi có rerank): với mỗi t, tỷ lệ câu có đáp án bị từ chối nhầm (điểm cao nhất < t) và tỷ lệ câu ngoài
  phạm vi bị từ chối đúng.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

from ocr_chunking.normalize import clean_text

THRESHOLDS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)


def matches(hit: dict, spec: dict) -> bool:
    return hit["document_id"] == spec["document_id"] and clean_text(spec["contains"]) in clean_text(hit["text"])


def ask(client: httpx.Client, target: str, query: str, mode: str, limit: int) -> tuple[list[dict], float | None]:
    if target == "ocr":
        response = client.post("/v1/search", json={"query": query, "limit": limit, "mode": mode})
        response.raise_for_status()
        return response.json()["results"], None
    base, _, rerank = mode.partition("+")
    response = client.post("/v1/retrieve", json={"query": query, "limit": limit, "mode": base, "rerank": rerank == "rerank"})
    response.raise_for_status()
    body = response.json()
    return body["results"], body.get("top_rerank")


def evaluate(client: httpx.Client, target: str, queries: list[dict], mode: str, limit: int = 10) -> dict:
    rows, latencies = [], []
    for q in queries:
        started = time.monotonic()
        hits, top = ask(client, target, q["query"], mode, limit)
        latencies.append((time.monotonic() - started) * 1000)
        answerable = q.get("answerable", True)
        ranks = [i + 1 for i, hit in enumerate(hits) if any(matches(hit, s) for s in q["relevant"])]
        found5 = sum(any(matches(h, s) for h in hits[:5]) for s in q["relevant"])
        rows.append({"id": q["id"], "type": q.get("type"), "answerable": answerable,
                     "first_rank": ranks[0] if ranks else None,
                     "recall5": found5 / len(q["relevant"]) if q["relevant"] else 0.0, "top_rerank": top,
                     "top1": f"{hits[0]['document_id']}: {hits[0]['text'][:80]}" if hits else None})

    def summary(subset):
        n = len(subset) or 1
        return {"queries": len(subset),
                "hit@1": round(sum(r["first_rank"] == 1 for r in subset) / n, 3),
                "hit@5": round(sum(bool(r["first_rank"]) and r["first_rank"] <= 5 for r in subset) / n, 3),
                "recall@5": round(sum(r["recall5"] for r in subset) / n, 3),
                "mrr@10": round(sum(1 / r["first_rank"] for r in subset if r["first_rank"]) / n, 3)}

    answerable = [r for r in rows if r["answerable"]]
    report = {"mode": mode, **summary(answerable),
              "by_type": {t: summary([r for r in answerable if r["type"] == t]) for t in sorted({r["type"] for r in answerable})},
              "latency_ms": {"median": round(statistics.median(latencies), 1), "max": round(max(latencies), 1)},
              "misses": [r for r in answerable if not r["first_rank"] or r["first_rank"] > 5]}
    out = [r for r in rows if not r["answerable"]]
    if any(r["top_rerank"] is not None for r in rows):
        def scores(subset):
            return sorted(r["top_rerank"] for r in subset if r["top_rerank"] is not None)
        report["top_rerank"] = {"answerable": scores(answerable), "out_of_scope": scores(out)}
        report["thresholds"] = [{"t": t,
                                 "false_reject": round(sum(r["top_rerank"] < t for r in answerable) / (len(answerable) or 1), 3),
                                 "correct_reject": round(sum(r["top_rerank"] < t for r in out) / (len(out) or 1), 3)}
                                for t in THRESHOLDS]
        report["rows"] = rows
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--target", choices=("ocr", "qa"), default="ocr")
    parser.add_argument("--url")
    parser.add_argument("--modes")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    url = args.url or ("http://127.0.0.1:8780" if args.target == "ocr" else "http://127.0.0.1:8782")
    modes = (args.modes or ("hybrid,dense,sparse" if args.target == "ocr" else "hybrid,hybrid+rerank")).split(",")
    queries = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]
    with httpx.Client(base_url=url, timeout=120) as client:
        ask(client, args.target, "khởi động", modes[-1], 1)  # nạp model trước khi đo
        report = [evaluate(client, args.target, queries, mode) for mode in modes]
    print(f"{'mode':15} {'hit@1':>6} {'hit@5':>6} {'rec@5':>6} {'MRR':>6} {'ms':>6}")
    for r in report:
        print(f"{r['mode']:15} {r['hit@1']:6.3f} {r['hit@5']:6.3f} {r['recall@5']:6.3f} {r['mrr@10']:6.3f} {r['latency_ms']['median']:6.0f}")
        for t, s in r["by_type"].items():
            print(f"  {t:12} hit@1={s['hit@1']:.3f} hit@5={s['hit@5']:.3f} MRR={s['mrr@10']:.3f} (n={s['queries']})")
        for miss in r["misses"]:
            print(f"  trượt {miss['id']} (hạng {miss['first_rank']}): top1 = {miss['top1']}")
        if "thresholds" in r:
            a, o = r["top_rerank"]["answerable"], r["top_rerank"]["out_of_scope"]
            print(f"  điểm rerank cao nhất: có đáp án min={a[0]:.3f} p10={a[len(a) // 10]:.3f} trung vị={statistics.median(a):.3f}"
                  + (f" | ngoài phạm vi max={o[-1]:.3f} p90={o[(len(o) * 9) // 10 - 1]:.3f} trung vị={statistics.median(o):.3f}" if o else ""))
            for row in r["thresholds"]:
                print(f"  t={row['t']:<5} từ chối nhầm={row['false_reject']:.3f} từ chối đúng={row['correct_reject']:.3f}")
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
