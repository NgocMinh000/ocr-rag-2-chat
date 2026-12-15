"""Nghiên cứu (Giai đoạn R): đọc lưới thô của UVDoc ONNX và đo độ cong.

Cách chạy: .venv/bin/python -I scripts/probe_uvdoc.py models/uvdoc.onnx ẢNH...
- Thêm tensor lưới thô `p2o.pd_op.add.41.0` (đầu vào của Resize.1, [1,2,45,31], toạ độ [-1,1])
  làm output phụ, chạy CPU, in độ lệch của lưới so với homography khớp nhất (‰ cạnh ảnh).
"""
import os, sys, time
import cv2, numpy as np, onnx, onnxruntime as ort

GRID = "p2o.pd_op.add.41.0"
m = onnx.load(sys.argv[1])
m.graph.output.append(onnx.helper.make_tensor_value_info(GRID, onnx.TensorProto.FLOAT, None))
sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
for f in sys.argv[2:]:
    im = cv2.imread(f)  # BGR, như PaddleX ReadImage(format="BGR")
    x = (im.astype(np.float32) / 255).transpose(2, 0, 1)[None]
    t = time.time(); _, grid = sess.run(None, {"image": x}); dt = time.time() - t
    G = grid[0]; gh, gw = G.shape[1:]
    ys, xs = np.mgrid[0:gh, 0:gw]
    dst = np.stack([xs / (gw - 1), ys / (gh - 1)], -1).reshape(-1, 2).astype(np.float32)
    src = np.stack([(G[0] + 1) / 2, (G[1] + 1) / 2], -1).reshape(-1, 2).astype(np.float32)
    H, _ = cv2.findHomography(dst, src, 0)
    dev = np.abs(cv2.perspectiveTransform(dst[None], H)[0] - src).max(1)
    print(f"{os.path.basename(f)[:60]:60s} {im.shape[1]}x{im.shape[0]} {dt:.2f}s "
          f"dev max={dev.max()*1e3:.1f}‰ p95={np.percentile(dev, 95)*1e3:.1f}‰ "
          f"cover x[{src[:,0].min():.2f},{src[:,0].max():.2f}] y[{src[:,1].min():.2f},{src[:,1].max():.2f}]")
