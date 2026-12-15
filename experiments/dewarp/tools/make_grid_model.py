"""Cắt graph UVDoc chỉ còn output lưới thô (bỏ Resize.1 + GridSample).

.venv/bin/python -I tools/make_grid_model.py models/uvdoc.onnx models/uvdoc_grid.onnx
"""
import hashlib, sys

import onnx
from onnx.utils import extract_model

SRC_SHA256 = "54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6"
GRID_TENSOR = "p2o.pd_op.add.41.0"

src, dst = sys.argv[1], sys.argv[2]
digest = hashlib.sha256(open(src, "rb").read()).hexdigest()
if digest != SRC_SHA256:
    sys.exit(f"sha256 mismatch for {src}: {digest}")
extract_model(src, dst, ["image"], [GRID_TENSOR])
m = onnx.load(dst)
onnx.checker.check_model(m)
ops = sorted({n.op_type for n in m.graph.node})
assert "GridSample" not in ops and [o.name for o in m.graph.output] == [GRID_TENSOR], ops
print(dst, hashlib.sha256(open(dst, "rb").read()).hexdigest(), len(m.graph.node), "nodes")
