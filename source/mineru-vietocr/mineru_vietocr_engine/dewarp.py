"""Nắn phẳng ảnh chụp trang giấy bị cong trước OCR (CPU, ONNX Runtime). Kế hoạch: engine/docs/PLAN_DEWARP.md.

Chạy SAU auto-rotate, trên ảnh đã xoay thẳng. Với một ảnh, dừng ở bước đầu tiên không đạt (ảnh giữ nguyên):

  [1] det PP-OCRv5 mobile: D = tỉ lệ diện tích chữ MinerU sẽ bỏ (điểm fast < 0.5) < d_need -> flat
  [2] UVDoc (graph đã cắt, chỉ trả lưới 45x31): C = độ cong (‰) < c_min            -> not_curved
  [3] lề m nhỏ nhất 0..m_max không làm mất vùng chữ nào                             -> content_loss
      [3b] luôn cộng thêm safety_margin ô
  [4] remap ảnh gốc theo lưới đã nới
  [5] det lại: D' > D + gain_tol                                                    -> no_gain
  [6]                                                                               -> dewarped
  [7] lượt 2 (max_passes): chạy lại [1]-[6] trên ảnh vừa nắn, lề an toàn refine_safety_margin; UVDoc một lượt
      để sót cong cục bộ ở trang cong mạnh. Lượt 2 dừng ở cổng nào thì giữ ảnh lượt 1.

Thuật toán và ngưỡng chép nguyên từ bản đã đánh giá độc lập (mineru-vietocr-dewarp, lượt R2b trên 100 ảnh
MDPBench VI); đổi ngưỡng thì phải đánh giá lại. Module nạp numpy/cv2/onnxruntime khi import: runtime chỉ import nó
trong worker/CLI, không ở API.
"""
from __future__ import annotations

import dataclasses
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

GRID_TENSOR = "p2o.pd_op.add.41.0"
UVDOC_GRID_SHA256 = "125957d5469208fb2fe9b6b5b598d848a6b6b7522082edd6748840f120fa60db"
DET_SHA256 = "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"
UVDOC_INPUT_HW = (712, 488)
DET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # PaddleX NormalizeImage, áp lên ảnh BGR
DET_STD = np.array([0.229, 0.224, 0.225], np.float32)
MAX_SIDE = 4096
MODES = ("on", "off", "force")
MODEL_DIR = "models-extra/dewarp"
GRID_MODEL_NAME = "uvdoc_grid.onnx"
DET_MODEL_NAME = "det.onnx"


@dataclasses.dataclass(frozen=True)
class Thresholds:
    d_need: float = 0.02          # [1] tỉ lệ diện tích chữ có điểm fast < box_thresh (khoá 2026-12-07, THRESHOLDS.md)
    c_min: float = 15.0           # [2] p95 lệch lưới so với homography, ‰ cạnh ảnh (khoá)
    m_max: int = 4                # [3] số ô ngoại suy tối đa mỗi phía
    gain_tol: float = 0.15        # [5] lưới an toàn: từ chối nếu D' > D + gain_tol (khoá)
    safety_margin: int = 4        # [3b] luôn nới thêm 4 ô (~9 % cao, ~13 % rộng mỗi phía) ngoài m tối thiểu
    edge_band: int = 3            # dải sát mép ảnh đã nắn (pixel det) – chỉ ghi report
    lost_char_frac: float = 0.25  # vùng "mất" khi phần nằm ngoài biên > 0.25 x (độ dày dòng)^2
                                  # (~1/4 ký tự; thay cho "> 5 % pixel của vùng", xem THRESHOLDS.md)
    min_region_frac: float = 2e-5  # bỏ vùng nhỏ hơn 0.002 % diện tích ảnh (nhiễu)
    box_thresh: float = 0.5       # ngưỡng điểm fast của MinerU (det_db_box_thresh)
    bin_thresh: float = 0.3       # ngưỡng nhị phân bản đồ xác suất (DB thresh)
    det_long_side: int = 1280
    max_passes: int = 2           # [7] nắn lại ảnh đã nắn (đủ cổng [1]-[5]) khi UVDoc còn thấy cong (C >= c_min)
    refine_safety_margin: int = 1  # [7] lề an toàn của lượt 2+: lượt 1 đã giữ đủ chữ, lề lớn chỉ làm trang nhỏ đi


# --------------------------------------------------------------------------- tiện ích
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def session(path: Path, sha256: str | None, threads: int) -> ort.InferenceSession:
    if sha256 is not None and sha256_file(path) != sha256:
        raise RuntimeError(f"sha256 mismatch: {path}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


# --------------------------------------------------------------------------- [1]/[5] đo chữ
@dataclasses.dataclass
class Regions:
    """Vùng chữ trên bản đồ xác suất det (toạ độ det, kích thước det_hw)."""
    labels: np.ndarray        # int32 (h, w), 0 = nền
    area: np.ndarray          # (n,) số pixel mỗi nhãn (chỉ số = nhãn); nhãn không hợp lệ -> 0
    score: np.ndarray         # (n,) điểm fast (trung bình prob trong minAreaRect)
    thick: np.ndarray         # (n,) cạnh ngắn của minAreaRect (≈ chiều cao dòng chữ, pixel det)
    det_hw: tuple[int, int]
    img_hw: tuple[int, int]

    @property
    def valid(self) -> np.ndarray:
        return self.area > 0

    @property
    def count(self) -> int:
        return int(self.valid.sum())

    def total_area(self) -> float:
        return float(self.area.sum())


def drop_rate(regions: Regions, box_thresh: float = 0.5) -> float:
    total = regions.total_area()
    if total <= 0:
        return 0.0
    return float(regions.area[(regions.score < box_thresh) & regions.valid].sum() / total)


def regions_from_prob(prob: np.ndarray, img_hw: tuple[int, int], th: Thresholds) -> Regions:
    h, w = prob.shape
    bitmap = (prob > th.bin_thresh).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bitmap, connectivity=8, ltype=cv2.CV_32S)
    area = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    area[0] = 0
    area[area < max(4.0, th.min_region_frac * h * w)] = 0
    score = np.zeros(n, np.float64)
    thick = np.zeros(n, np.float64)
    # CCOMP: mức trên = biên ngoài của MỌI component (kể cả nằm trong lỗ của component khác)
    contours, hier = cv2.findContours(bitmap, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    for c, (_, _, _, parent) in zip(contours, hier[0] if hier is not None else []):
        if parent != -1:  # biên của lỗ
            continue
        x0, y0 = c[0, 0]
        lab = labels[y0, x0]
        if area[lab] == 0 or score[lab] > 0:
            continue
        rect = cv2.minAreaRect(c)
        thick[lab] = max(1.0, min(rect[1]))
        box = cv2.boxPoints(rect)
        # như DB box_score_fast: fillPoly trong bbox cục bộ
        xmin, xmax = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1)), int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
        ymin, ymax = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1)), int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), np.uint8)
        cv2.fillPoly(mask, [np.round(box - [xmin, ymin]).astype(np.int32)], 1)
        score[lab] = max(float(cv2.mean(prob[ymin:ymax + 1, xmin:xmax + 1], mask)[0]), 1e-9)
    return Regions(labels, area, score, thick, (h, w), img_hw)


class TextProbe:
    """PP-OCRv5 mobile det (ONNX) – chỉ làm thước đo cho cổng quyết định."""

    def __init__(self, model: Path, sha256: str | None = DET_SHA256, threads: int = 4, th: Thresholds = Thresholds()):
        self.sess = session(model, sha256, threads)
        self.input = self.sess.get_inputs()[0].name
        self.th = th

    def regions(self, img: np.ndarray) -> Regions:
        h, w = img.shape[:2]
        s = self.th.det_long_side / max(h, w)
        nh, nw = max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32)
        x = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        x = ((x.astype(np.float32) / 255 - DET_MEAN) / DET_STD).transpose(2, 0, 1)[None]
        prob = self.sess.run(None, {self.input: x})[0][0, 0]
        return regions_from_prob(prob, (h, w), self.th)


# --------------------------------------------------------------------------- [2]/[3]/[4] lưới
class GridModel:
    """UVDoc đã cắt graph: ảnh BGR 0..1 -> lưới thô (2, 45, 31), toạ độ [-1, 1] trên ảnh vào."""

    def __init__(self, model: Path, sha256: str | None = UVDOC_GRID_SHA256, threads: int = 4,
                 input_long: int | None = None):
        self.sess = session(model, sha256, threads)
        self.input_long = input_long  # None = ảnh đầy đủ (đúng như Paddle); số = thu nhỏ INTER_AREA trước

    def grid(self, img: np.ndarray) -> np.ndarray:
        x = img
        if self.input_long and max(img.shape[:2]) > self.input_long:
            s = self.input_long / max(img.shape[:2])
            x = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        x = (x.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        return self.sess.run(None, {"image": x})[0][0].astype(np.float64)


def curvature(grid: np.ndarray) -> float:
    """p95 độ lệch (‰ cạnh ảnh, chuẩn hoá [0,1]) giữa lưới và homography khớp nhất (bình phương tối thiểu)."""
    gh, gw = grid.shape[1:]
    ys, xs = np.mgrid[0:gh, 0:gw]
    dst = np.stack([xs / (gw - 1), ys / (gh - 1)], -1).reshape(-1, 2)
    src = np.stack([(grid[0] + 1) / 2, (grid[1] + 1) / 2], -1).reshape(-1, 2)
    H, _ = cv2.findHomography(dst, src, 0)
    if H is None:
        return float("inf")
    proj = cv2.perspectiveTransform(dst[None], H)[0]
    return float(np.percentile(np.abs(proj - src).max(1), 95) * 1e3)


def extrapolate(grid: np.ndarray, m: int) -> np.ndarray:
    """Nới lưới m ô mỗi phía bằng ngoại suy tuyến tính theo hàng/cột biên."""
    g = grid
    for _ in range(m):
        g = np.concatenate([2 * g[:, :1] - g[:, 1:2], g, 2 * g[:, -1:] - g[:, -2:-1]], 1)
        g = np.concatenate([2 * g[:, :, :1] - g[:, :, 1:2], g, 2 * g[:, :, -1:] - g[:, :, -2:-1]], 2)
    return g


def to_pixels(grid: np.ndarray, w: int, h: int) -> np.ndarray:
    """[-1,1] -> pixel (align_corners=1, như GridSample của UVDoc). -> (gh, gw, 2) [x, y]."""
    return np.stack([(grid[0] + 1) / 2 * (w - 1), (grid[1] + 1) / 2 * (h - 1)], -1)


def boundary(grid: np.ndarray, w: int, h: int) -> np.ndarray:
    """Đa giác biên (theo chiều kim đồng hồ) của lưới, pixel ảnh (w, h)."""
    p = to_pixels(grid, w, h)
    return np.concatenate([p[0], p[1:, -1], p[-1, ::-1][1:], p[::-1, 0][1:-1]])


def lost_regions(regions: Regions, grid: np.ndarray, char_frac: float = 0.25) -> int:
    """Số vùng chữ có phần nằm ngoài biên lưới lớn hơn char_frac x thick^2 (≈ một phần tư ký tự).

    Ngưỡng tuyệt đối theo cỡ chữ: một dòng dài mất 1 chữ cái ở đầu dòng vẫn bị tính là mất
    (ngưỡng tương đối "5 % pixel của vùng" đã để lọt ca này trên tập test – slide_11).
    """
    h, w = regions.det_hw
    inside = np.zeros((h, w), np.uint8)
    cv2.fillPoly(inside, [np.round(boundary(grid, w, h)).astype(np.int32)], 1)
    outside = np.bincount(regions.labels[inside == 0].ravel(), minlength=len(regions.area))
    limit = np.maximum(2.0, char_frac * regions.thick ** 2)
    return int(((outside > limit) & regions.valid).sum())


def edge_regions(regions: Regions, band: int = 3) -> int:
    """Số vùng chữ chạm dải `band` pixel (det) sát mép khung ảnh – dấu hiệu chữ bị cắt ở mép."""
    lab = regions.labels
    edge = np.concatenate([lab[:band].ravel(), lab[-band:].ravel(), lab[:, :band].ravel(), lab[:, -band:].ravel()])
    hit = np.zeros(len(regions.area), bool)
    hit[np.unique(edge)] = True
    return int((hit & regions.valid).sum())


def page_size(grid: np.ndarray, w: int, h: int, max_side: int = MAX_SIDE) -> tuple[int, int]:
    """Kích thước ảnh ra theo độ dài cung của lưới (giữ mật độ pixel gốc), cạnh dài <= max_side."""
    p = to_pixels(grid, w, h)
    pw = float(np.median(np.linalg.norm(np.diff(p, axis=1), axis=-1).sum(1)))
    ph = float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=-1).sum(0)))
    s = min(1.0, max_side / max(pw, ph, 1.0))
    return max(32, round(pw * s)), max(32, round(ph * s))


def upsample_grid(grid: np.ndarray, out_w: int, out_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Phóng lưới (2, gh, gw) lên (out_h, out_w) bilinear, align_corners (điểm i <-> i*(gh-1)/(H-1))."""
    gh, gw = grid.shape[1:]
    x = (np.arange(out_w, dtype=np.float32) * ((gw - 1) / max(out_w - 1, 1)))
    y = (np.arange(out_h, dtype=np.float32) * ((gh - 1) / max(out_h - 1, 1)))
    mx, my = np.broadcast_to(x, (out_h, out_w)), np.broadcast_to(y[:, None], (out_h, out_w))
    gx = cv2.remap(grid[0].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    gy = cv2.remap(grid[1].astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return gx, gy


def _lerp_axis(n_out: int, n_grid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(n_out, dtype=np.float64) * ((n_grid - 1) / max(n_out - 1, 1))
    i0 = np.minimum(np.floor(t).astype(np.int64), n_grid - 2)
    return i0, i0 + 1, t - i0


def upsample_grid_exact(grid: np.ndarray, out_w: int, out_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Như upsample_grid nhưng tính bằng float64 (không qua lượng tử hoá của cv2.remap)."""
    y0, y1, fy = _lerp_axis(out_h, grid.shape[1])
    x0, x1, fx = _lerp_axis(out_w, grid.shape[2])
    out = []
    for g in grid:
        rows = g[y0] * (1 - fy)[:, None] + g[y1] * fy[:, None]           # (out_h, gw)
        out.append((rows[:, x0] * (1 - fx) + rows[:, x1] * fx).astype(np.float32))
    return out[0], out[1]


def unwarp(img: np.ndarray, grid: np.ndarray, *, size_mode: str = "aspect", border: str = "white",
           interp: str = "cubic", max_side: int = MAX_SIDE) -> np.ndarray:
    """Lấy mẫu ảnh gốc theo lưới (đã nới nếu cần). size_mode 'same' + border 'black' + interp 'linear'
    = tương đương output của UVDoc/Paddle."""
    h, w = img.shape[:2]
    if size_mode == "same":
        ow, oh = w, h
    elif size_mode == "aspect":
        ow, oh = page_size(grid, w, h, max_side)
    else:
        raise ValueError(size_mode)
    gx, gy = upsample_grid_exact(grid, ow, oh)
    mx = (gx + 1) * (0.5 * (w - 1))
    my = (gy + 1) * (0.5 * (h - 1))
    flags = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC}[interp]
    value = {"white": (255, 255, 255), "black": (0, 0, 0)}[border]
    return cv2.remap(img, mx, my, flags, borderMode=cv2.BORDER_CONSTANT, borderValue=value)


# --------------------------------------------------------------------------- quyết định (hàm thuần)
def gate_need(d: float, c: float | None, th: Thresholds, mode: str) -> str | None:
    """Bước [1]/[2]. c=None: mới có D. -> reason để dừng, hoặc None (đi tiếp)."""
    if mode == "force":
        return None
    if d < th.d_need:
        return "flat"
    if c is not None and c < th.c_min:
        return "not_curved"
    return None


def choose_margin(lost_by_margin: list[int]) -> int | None:
    """Bước [3]: lề nhỏ nhất không mất vùng chữ nào (lost_by_margin[m] = số vùng mất với lề m)."""
    return next((m for m, lost in enumerate(lost_by_margin) if lost == 0), None)


def gate_gain(d_before: float, d_after: float, th: Thresholds, mode: str) -> str | None:
    """Bước [5] – lưới an toàn: từ chối khi ảnh nắn làm chữ "rơi" nhiều hơn hẳn (D' > D + gain_tol).

    Hiệu chỉnh trên calib (THRESHOLDS.md): điều kiện ban đầu D' <= 0.5*D chỉ chặn nhầm 2 ảnh có lợi
    (+27.3 và +2.7 điểm F1) vì D' kém tin cậy trên ảnh mờ; mức tăng D' lớn nhất quan sát được là 0.097.
    Số vùng chữ / tỉ lệ diện tích chữ chỉ ghi vào report (dao động 10-16 % ngay cả khi không mất chữ);
    bảo đảm không mất chữ là kiểm tra hình học từng vùng ở bước [3].
    """
    if mode == "force":
        return None
    if d_after > d_before + th.gain_tol:
        return "no_gain"
    return None


# --------------------------------------------------------------------------- điều phối
class Dewarper:
    def __init__(self, models_dir: Path, *, threads: int = 4, th: Thresholds = Thresholds(),
                 size_mode: str = "aspect", border: str = "white", interp: str = "cubic",
                 grid_input_long: int | None = None, check_sha: bool = True):
        """models_dir chứa uvdoc_grid.onnx và det.onnx (bố cục của engine/models-extra/dewarp)."""
        models_dir = Path(models_dir)
        self.th = th
        self.probe = TextProbe(models_dir / DET_MODEL_NAME, DET_SHA256 if check_sha else None, threads, th)
        self.grid_model = GridModel(models_dir / GRID_MODEL_NAME, UVDOC_GRID_SHA256 if check_sha else None,
                                    threads, grid_input_long)
        self.size_mode, self.border, self.interp = size_mode, border, interp

    def run(self, img: np.ndarray, mode: str = "on", *, safety_margin: int | None = None) -> tuple[np.ndarray | None, dict]:
        """-> (ảnh đã nắn | None, report). Có thể raise; runtime bắt lỗi và giữ ảnh gốc."""
        th, rep, t = self.th, {}, time.perf_counter()
        h, w = img.shape[:2]
        before = self.probe.regions(img)
        d = drop_rate(before, th.box_thresh)
        rep.update(d=round(d, 4), regions=before.count, t_det=round(time.perf_counter() - t, 3))
        if reason := gate_need(d, None, th, mode):
            return None, dict(rep, reason=reason)

        t = time.perf_counter()
        grid = self.grid_model.grid(img)
        c = curvature(grid)
        rep.update(c=round(c, 2), t_grid=round(time.perf_counter() - t, 3))
        if reason := gate_need(d, c, th, mode):
            return None, dict(rep, reason=reason)

        lost = []
        for m in range(th.m_max + 1):
            lost.append(lost_regions(before, extrapolate(grid, m), th.lost_char_frac))
            if lost[-1] == 0:
                break
        rep["lost_by_margin"] = lost
        m = choose_margin(lost)
        if m is None:
            return None, dict(rep, reason="content_loss")
        # [3b] lề an toàn: det không thấy chữ vừa cong vừa xoay mạnh ở góc trang (slide_11 tập test mất
        # chữ "C" dù [3] báo 0 vùng mất), nên luôn nới thêm safety_margin ô ngoài mức tối thiểu.
        m += th.safety_margin if safety_margin is None else safety_margin
        g = extrapolate(grid, m)
        t = time.perf_counter()
        out = unwarp(img, g, size_mode=self.size_mode, border=self.border, interp=self.interp)
        rep.update(margin=m, out_size=[out.shape[1], out.shape[0]], t_remap=round(time.perf_counter() - t, 3))
        t = time.perf_counter()
        after = self.probe.regions(out)
        t_det_after = time.perf_counter() - t
        rep["edge_regions_after"] = edge_regions(after, th.edge_band)  # chỉ để theo dõi, không làm cổng
        dh, dw = before.det_hw
        page_area = abs(cv2.contourArea(boundary(g, dw, dh).astype(np.float32))) or 1.0
        out_area = float(after.det_hw[0] * after.det_hw[1])
        d_after = drop_rate(after, th.box_thresh)
        rep.update(d_after=round(d_after, 4), regions_after=after.count,
                   text_frac=round(before.total_area() / page_area, 4),
                   text_frac_after=round(after.total_area() / out_area, 4),
                   t_det_after=round(t_det_after, 3))
        if reason := gate_gain(d, d_after, th, mode):
            return None, dict(rep, reason=reason)
        return out, dict(rep, reason="dewarped")


def run_passes(dewarper, img: np.ndarray, mode: str = "on") -> tuple[np.ndarray | None, dict, list[dict]]:
    """[7] -> (ảnh nắn cuối | None, report lượt 1, report các lượt sau). Lượt sau dừng ở cổng -> giữ lượt trước.

    Lượt sau luôn ở chế độ "on" (đủ cổng) dù lượt 1 là "force": chỉ nắn tiếp khi còn cong thật.
    """
    th = getattr(dewarper, "th", None) or Thresholds()
    out, rep = dewarper.run(img, mode)
    refines: list[dict] = []
    while out is not None and len(refines) + 1 < th.max_passes:
        nxt, r = dewarper.run(out, "on", safety_margin=th.refine_safety_margin)
        refines.append(r)
        if nxt is None:
            break
        out = nxt
    return out, rep, refines


# --------------------------------------------------------------------------- tích hợp engine


def model_dir(bundle: Path) -> Path:
    return Path(bundle) / MODEL_DIR


def load(bundle: Path, threads: int = 4) -> Dewarper:
    """Dewarper từ models-extra/dewarp của bundle (kiểm SHA-256 cả hai model)."""
    return Dewarper(model_dir(bundle), threads=threads)


def base_report(*, enabled: bool, skipped_reason: str | None = None) -> dict:
    th = Thresholds()
    return dict(enabled=enabled, grid_model_sha256=UVDOC_GRID_SHA256, det_model_sha256=DET_SHA256,
                thresholds=dict(d_need=th.d_need, c_min=th.c_min, m_max=th.m_max, safety_margin=th.safety_margin,
                                gain_tol=th.gain_tol, lost_char_frac=th.lost_char_frac,
                                max_passes=th.max_passes, refine_safety_margin=th.refine_safety_margin),
                skipped_reason=skipped_reason, seconds=0.0, pages=[])


def skip_reason(suffix: str, *, enabled: bool) -> str | None:
    """None khi ảnh phải được xét nắn; ngược lại lý do bỏ qua (chỉ ảnh raster mới được nắn)."""
    from .cli import IMAGE_SUFFIXES

    if not enabled:
        return "disabled"
    if suffix in {".docx", ".pptx", ".xlsx"}:
        return "office"
    if suffix == ".txt":
        return "text_passthrough"
    if suffix not in IMAGE_SUFFIXES:
        return "not_image"
    return None


def dewarp_pil(image, dewarper: Dewarper) -> tuple[object | None, dict]:
    """PIL RGB (đã thẳng) -> (PIL RGB đã nắn | None, report trang). Có thể raise; runtime bắt lỗi."""
    from PIL import Image

    started = time.perf_counter()
    bgr = np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    out, rep, refines = run_passes(dewarper, bgr, "on")
    done = [r for r in refines if r["reason"] == "dewarped"]
    last = done[-1] if done else rep
    # d, c, margin: lượt 1; d_after, out_size: ảnh cuối cùng; refine: từng lượt sau (kể cả lượt dừng ở cổng)
    page = dict(page=1, applied=out is not None, reason=rep["reason"], d=rep.get("d"), c=rep.get("c"),
                d_after=last.get("d_after"), margin=rep.get("margin"), in_size=[bgr.shape[1], bgr.shape[0]],
                out_size=last.get("out_size"), passes=(1 + len(done)) if out is not None else 0,
                refine=[{k: r.get(k) for k in ("reason", "d", "c", "d_after", "margin")} for r in refines],
                seconds=round(time.perf_counter() - started, 3))
    if out is None:
        return None, page
    return Image.fromarray(np.ascontiguousarray(out[:, :, ::-1])), page


def bend(image, amplitude: float = 0.35, pad: float = 0.12):
    """Ảnh mẫu cho warm-up: đặt trang lên nền xám rồi uốn các dòng thành cung (biên độ theo chiều cao trang).

    Với examples/mineru_vi_test.png (dải 5 dòng, 1400x500): biên độ ≤ 0.2 vẫn ra flat (D = 0); 0.3 ra dewarped
    (D 0.25 -> D' 0), nên mặc định 0.35 để còn khoảng an toàn.
    """
    from PIL import Image

    src = np.asarray(image.convert("RGB"))
    h, w = src.shape[:2]
    p = round(pad * max(h, w))
    canvas = np.full((h + 2 * p, w + 2 * p, 3), 110, np.uint8)
    canvas[p:p + h, p:p + w] = src
    H, W = canvas.shape[:2]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    shift = amplitude * h * np.sin(np.pi * xs / (W - 1))
    out = cv2.remap(canvas, xs, ys + shift.astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=(110, 110, 110))
    return Image.fromarray(out)
