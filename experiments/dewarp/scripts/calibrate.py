"""Giai đoạn 3: ghép số đo (measure-calib) với ΔF1 thật (R0c -> R1c) và quét ngưỡng.

.venv/bin/python -I scripts/calibrate.py
Quy tắc chọn (plan 4.4): chỉ xét ảnh qua được bước [3] (không content_loss) và [5] (D' <= gain_ratio*D).
  - D20 + P15 + B25 của calib: in bảng ΔF1 theo D, C.
  - Với mỗi cặp (D_NEED, C_MIN): số ảnh được nắn, tổng/trung bình ΔF1, số ảnh ΔF1 < -1 điểm,
    số trang số bị kích hoạt.
"""
import json, pathlib, itertools

ROOT = pathlib.Path(__file__).resolve().parents[1]
meas = {r["image"]: r for r in map(json.loads, open(ROOT / "runs/measure-calib.jsonl"))}
s0 = {r["image"]: r for r in map(json.loads, open(ROOT / "runs/R0c/scores.jsonl"))}
s1 = {r["image"]: r for r in map(json.loads, open(ROOT / "runs/R1c/scores.jsonl"))}
GAIN = 0.5
rows = []
for img, m in meas.items():
    r = dict(image=img, group=m["group"], d=m.get("d"), c=m.get("c"), d_after=m.get("d_after"), reason=m["reason"])
    if img in s0 and img in s1 and s0[img].get("word_f1") is not None:
        r.update(f0=s0[img]["word_f1"], f1=s1[img]["word_f1"], df=s1[img]["word_f1"] - s0[img]["word_f1"],
                 t0=s0[img].get("teds"), t1=s1[img].get("teds"))
    r["gain_ok"] = m["reason"] == "dewarped" and m.get("d_after") is not None and m["d_after"] <= GAIN * m["d"]
    rows.append(r)
rows.sort(key=lambda r: (r["d"] or 0))
print(f"{'g':1s} {'image':52s} {'D':>6s} {'C':>6s} {'Dafter':>6s} {'gain':>4s} {'F1 R0':>6s} {'R1':>6s} {'ΔF1':>6s} {'TEDS0':>6s} {'TEDS1':>6s}")
for r in rows:
    f = lambda k: f"{r[k]*100:6.1f}" if r.get(k) is not None else "     -"
    print(f"{r['group']} {r['image'][:52]:52s} {r['d']:6.3f} {r['c']:6.1f} {('%6.3f' % r['d_after']) if r['d_after'] is not None else '     -'} "
          f"{'ok' if r['gain_ok'] else ('LOSS' if r['reason']=='content_loss' else 'no'):>4s} {f('f0')} {f('f1')} {f('df')} {f('t0')} {f('t1')}")

print("\nQuét ngưỡng (chỉ ảnh qua [3] và [5]):")
print(f"{'D_NEED':>6s} {'C_MIN':>5s} {'n':>3s} {'B':>3s} {'P':>3s} {'Dig':>3s} {'sumΔF1':>7s} {'meanΔF1':>7s} {'#<-1':>4s} {'missedB+':>8s}")
for dn, cm in itertools.product([0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15], [10, 12, 14, 15, 16, 18, 20]):
    sel = [r for r in rows if r["d"] >= dn and r["c"] >= cm and r["gain_ok"]]
    ph = [r for r in sel if "df" in r]
    dig = sum(r["group"] == "D" for r in sel)
    missed = [r for r in rows if "df" in r and r not in sel and r["df"] > 0.01]
    s = sum(r["df"] for r in ph)
    print(f"{dn:6.2f} {cm:5.0f} {len(sel):3d} {sum(r['group']=='B' for r in sel):3d} {sum(r['group']=='P' for r in sel):3d} {dig:3d} "
          f"{s*100:7.1f} {(s/len(ph)*100 if ph else 0):7.2f} {sum(r['df'] < -0.01 for r in ph):4d} {len(missed):8d}")
json.dump(rows, open(ROOT / "runs/calibration.json", "w"), ensure_ascii=False, indent=1)
