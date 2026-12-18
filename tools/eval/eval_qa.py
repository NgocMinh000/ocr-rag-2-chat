"""Đánh giá câu trả lời của qa (POST /v1/answer, JSON) trên bộ câu hỏi data/eval/qa.jsonl.

Chấm tự động phần đo được:
- câu có đáp án / nối tiếp: có trả lời không (hay từ chối nhầm), trích dẫn đúng tài liệu, đoạn được trích có cụm
  `evidence`, câu trả lời có đủ các ý `keys` (regex, không phân biệt hoa thường);
- câu ngoài phạm vi / gần chủ đề: có từ chối không (`insufficient_evidence` hoặc `clarify`);
- độ trễ p50/p95.
Xuất CSV (UTF-8 BOM, mở được bằng Excel) để người chấm độ đúng: đúng / đúng một phần / sai / bịa.

    .venv/bin/python tools/eval/eval_qa.py --url http://127.0.0.1:8782 --set data/eval/qa.jsonl \\
        --out data/eval/report-answer.json --grading data/eval/grading-answer.csv [--only followup] [--label auto]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path

import httpx

ANSWERABLE = {"answerable", "followup"}
REFUSED = {"insufficient_evidence", "clarify"}


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).lower()


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def grade(item: dict, result: dict) -> dict:
    status = result.get("status")
    row = {"status": status}
    if item["type"] in ANSWERABLE:
        cites = result.get("citations") or []
        answer = norm(result.get("answer", ""))
        row["answered"] = status == "answered"
        row["cited_doc"] = any(c["document_id"] == item["document_id"] for c in cites)
        row["evidence"] = any(c["document_id"] == item["document_id"] and norm(item["evidence"]) in norm(c["text"])
                              for c in cites)
        row["keys"] = row["answered"] and all(re.search(key, answer, re.IGNORECASE) for key in item["keys"])
        row["missing_keys"] = [k for k in item["keys"] if not re.search(k, answer, re.IGNORECASE)] if row["answered"] else []
        row["retrieved_doc"] = any(s["document_id"] == item["document_id"] for s in result.get("sources") or [])
    else:
        row["refused"] = status in REFUSED
    return row


def summarize(rows: list[dict]) -> dict:
    def rate(subset, key):
        return round(sum(1 for r in subset if r["auto"][key]) / len(subset), 3) if subset else None

    out = {}
    for name, types in (("answerable", {"answerable"}), ("followup", {"followup"}),
                        ("out_of_scope", {"out_of_scope"}), ("near_miss", {"near_miss"})):
        subset = [r for r in rows if r["type"] in types and "auto" in r]
        if not subset:
            continue
        if types <= ANSWERABLE:
            out[name] = {"n": len(subset), "answered": rate(subset, "answered"), "retrieved_doc": rate(subset, "retrieved_doc"),
                         "cited_doc": rate(subset, "cited_doc"), "evidence": rate(subset, "evidence"), "keys": rate(subset, "keys")}
        else:
            out[name] = {"n": len(subset), "refused": rate(subset, "refused")}
    called = [r for r in rows if r.get("timing_ms", {}).get("llm")]
    totals = [r["timing_ms"]["total"] for r in rows if r.get("timing_ms")]
    out["latency_ms"] = {
        "total_p50": percentile(totals, .5), "total_p95": percentile(totals, .95),
        "llm_calls_total_p50": percentile([r["timing_ms"]["total"] for r in called], .5),
        "llm_calls_total_p95": percentile([r["timing_ms"]["total"] for r in called], .95),
        "llm_p50": percentile([r["timing_ms"]["llm"] for r in called], .5),
        "analyze_p50": percentile([r["timing_ms"]["analyze"] for r in rows if r.get("timing_ms", {}).get("analyze")], .5),
        "completion_tokens_p50": percentile([r["llm_usage"]["completion_tokens"] for r in called if r.get("llm_usage")], .5),
    }
    out["errors"] = sum(1 for r in rows if "error" in r)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8782")
    parser.add_argument("--set", type=Path, default=Path("data/eval/qa.jsonl"))
    parser.add_argument("--out", type=Path, required=True, help="báo cáo JSON (kết quả từng câu + tổng hợp)")
    parser.add_argument("--grading", type=Path, help="CSV cho người chấm")
    parser.add_argument("--only", action="append", help="chỉ chạy loại câu này (lặp lại được)")
    parser.add_argument("--label", default="", help="ghi vào báo cáo, ví dụ cấu hình đang chạy")
    args = parser.parse_args(argv)

    items = [json.loads(line) for line in args.set.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.only:
        items = [i for i in items if i["type"] in args.only]
    rows = []
    with httpx.Client(base_url=args.url.rstrip("/"), timeout=600) as client:
        for item in items:
            body = {"question": item["question"], "history": item.get("history", []), "options": {"debug": True}}
            started = time.monotonic()
            response = client.post("/v1/answer", json=body)
            row = {"id": item["id"], "type": item["type"], "question": item["question"], "gold": item.get("gold", ""),
                   "wall_ms": round((time.monotonic() - started) * 1000)}
            if response.status_code != 200:
                row["error"] = f"HTTP {response.status_code}: {response.text[:200]}"
                print(f"{item['id']}: {row['error']}", flush=True)
                rows.append(row)
                continue
            result = response.json()
            row.update(status=result["status"], answer=result["answer"], query=result["query"],
                       citations=[{k: c.get(k) for k in ("n", "document_id", "page", "text", "rerank_score")} for c in result["citations"]],
                       sources=[{k: s.get(k) for k in ("document_id", "page", "rerank_score")} for s in result["sources"]],
                       timing_ms=result["timing_ms"], llm_usage=result.get("llm_usage"),
                       top_rerank=(result.get("debug") or {}).get("top_rerank"),
                       invalid_citations=(result.get("debug") or {}).get("invalid_citations"))
            row["auto"] = grade(item, {**result})
            flag = ("OK " if row["auto"].get("keys") or row["auto"].get("refused") else "-- ")
            print(f"{flag}{item['id']:4s} {result['status']:22s} {result['timing_ms'].get('total', 0):7.0f}ms "
                  f"{result['answer'][:110]!r}", flush=True)
            rows.append(row)

    summary = summarize(rows)
    args.out.write_text(json.dumps({"label": args.label, "set": str(args.set), "summary": summary, "rows": rows},
                                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.grading:
        with args.grading.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "loại", "câu hỏi", "đáp án chuẩn", "trạng thái", "câu trả lời", "trích dẫn",
                             "tự động", "chấm (đúng / một phần / sai / bịa / từ chối đúng / từ chối nhầm)", "ghi chú"])
            for r in rows:
                auto = r.get("auto", {})
                verdict = ("đủ ý" if auto.get("keys") else f"thiếu {auto.get('missing_keys')}") if r["type"] in ANSWERABLE \
                    else ("từ chối" if auto.get("refused") else "có trả lời")
                cites = "; ".join(f"[{c['n']}] {c['document_id']} tr.{c['page'] + 1}" for c in r.get("citations", []))
                writer.writerow([r["id"], r["type"], r["question"], r["gold"], r.get("status", r.get("error")),
                                 r.get("answer", ""), cites, verdict, "", ""])
    return 0 if not summary["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
