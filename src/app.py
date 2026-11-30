"""Local NeuroScan web application. ONNX dependencies load only for inference."""
import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / "web"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
DEMO_SAMPLES = ROOT / "data" / "demo_samples"
LABELS = ("Glioma", "Meningioma", "Pituitary Tumor", "No Tumor")
MAX_BYTES = 10 * 1024 * 1024

LABEL_META = {
    "Glioma": {
        "vi": "U thần kinh đệm",
        "severity": "tumor",
        "note": "Khối u xuất phát từ tế bào thần kinh đệm, thường có biên thâm nhiễm không đều trên lát cắt T1.",
    },
    "Meningioma": {
        "vi": "U màng não",
        "severity": "tumor",
        "note": "Khối u bám màng não, thường nằm sát rìa vỏ sọ; các ca kích thước nhỏ dễ nhầm với mô lành.",
    },
    "Pituitary Tumor": {
        "vi": "U tuyến yên",
        "severity": "tumor",
        "note": "Khối u khu trú vùng hố yên (sella turcica), thường quan sát rõ nhất trên lát cắt Sagittal và Coronal.",
    },
    "No Tumor": {
        "vi": "Không phát hiện khối u",
        "severity": "normal",
        "note": "Không ghi nhận tín hiệu khối choán chỗ bất thường trên lát cắt MRI hiện tại.",
    },
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def config_for(folder):
    path = folder / "model_config.json"
    if not path.is_file():
        raise ValueError("Thiếu model_config.json.")
    try:
        c = read_json(path)
    except (ValueError, UnicodeError) as exc:
        raise ValueError("model_config.json không phải JSON UTF-8 hợp lệ.") from exc
    if not isinstance(c, dict):
        raise ValueError("model_config.json phải chứa một đối tượng JSON.")

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    labels = c.get("labels")
    check(isinstance(labels, list) and all(isinstance(x, str) for x in labels)
          and sorted(labels) == sorted(LABELS), "labels phải chứa đúng bốn lớp, không trùng.")
    channels, size = c.get("channels"), c.get("size")
    check(type(channels) is int and channels in (1, 3), "channels phải là 1 hoặc 3.")
    check(c.get("layout") in ("NCHW", "NHWC"), "layout phải là NCHW hoặc NHWC.")
    check(c.get("output_type") in ("logits", "probabilities"),
          "output_type phải là logits hoặc probabilities.")
    check(c.get("resize") in ("bilinear", "bicubic", "nearest", "lanczos"),
          "resize không được hỗ trợ.")
    check(type(c.get("exif_transpose", True)) is bool, "exif_transpose phải là boolean.")
    check(isinstance(size, list) and len(size) == 2
          and all(type(x) is int and 1 <= x <= 2048 for x in size),
          "size phải là [rộng, cao], mỗi chiều từ 1 đến 2048.")

    def number(x):
        return type(x) in (int, float) and abs(x) <= 3.4e38 and isfinite(x)

    check(number(c.get("scale")), "scale phải là số hữu hạn.")
    for key in ("mean", "std"):
        values = c.get(key)
        check(isinstance(values, list) and len(values) == channels and all(number(v) for v in values),
              f"{key} phải có {channels} số hữu hạn.")
    check(all(v >= 1.17549435e-38 for v in c["std"]), "std phải lớn hơn 0 trong float32.")
    for key in ("name", "input_name", "output_name"):
        value = c.get(key)
        check(value is None or isinstance(value, str) and bool(value.strip()),
              f"{key} phải là chuỗi không rỗng hoặc null.")
    architecture = c.get("architecture")
    if architecture is not None:
        check(architecture in ("resnet50", "efficientnet_b0", "swin_tiny", "swin_t", "swin_s", "swin_b",
                               "swin_v2_t", "swin_v2_s", "swin_v2_b"), "Kiến trúc PyTorch chưa được hỗ trợ.")
        check(channels == 3 and c["layout"] == "NCHW", "Mô hình PyTorch cần RGB và NCHW.")
    model = folder / ("model.pth" if architecture else "model.onnx")
    check(model.is_file(), f"Thiếu {model.name}.")
    check(model.stat().st_size > 0, f"{model.name} là file rỗng.")
    return c


def registry():
    result = []
    if not MODELS.is_dir():
        return result
    for folder in sorted(MODELS.iterdir()):
        if not folder.is_dir() or folder.name == "templates" or not re.fullmatch(r"[a-zA-Z0-9_-]+", folder.name):
            continue
        item = {"id": folder.name, "name": folder.name, "ready": False}
        try:
            c = config_for(folder)
            item.update(name=str(c.get("name") or folder.name), ready=True)
        except ValueError as exc:
            item["error"] = str(exc)
        except OSError:
            item["error"] = "Không đọc được file cấu hình hoặc mô hình."
        result.append(item)
    return result


@lru_cache(maxsize=8)
def session(path, modified):
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def resized_image(payload, c):
    from PIL import Image, ImageOps
    with Image.open(BytesIO(payload)) as image:
        if image.format not in ("JPEG", "PNG") or image.width * image.height > 20_000_000:
            raise ValueError("Chỉ hỗ trợ JPG/PNG tối đa 20 triệu pixel.")
        if c.get("exif_transpose", True):
            image = ImageOps.exif_transpose(image)
        image = image.convert("RGB" if c["channels"] == 3 else "L")
        return image.resize(tuple(c["size"]), getattr(Image.Resampling, c["resize"].upper()))


def preprocess(payload, c):
    import numpy as np
    arr = np.asarray(resized_image(payload, c), dtype=np.float32)
    if c["channels"] == 1:
        arr = arr[..., None]
    mean = np.asarray(c["mean"], dtype=np.float32)
    std = np.asarray(c["std"], dtype=np.float32)
    scale = float(c["scale"])
    if (mean.shape != (c["channels"],) or std.shape != mean.shape or
            not np.isfinite(mean).all() or not np.isfinite(std).all() or
            (std <= 0).any() or not np.isfinite(scale)):
        raise ValueError("Thông số chuẩn hóa không hợp lệ.")
    arr = (arr * scale - mean) / std
    if c["layout"] == "NCHW":
        arr = arr.transpose(2, 0, 1)
    return np.ascontiguousarray(arr[None], dtype=np.float32)


def predict(folder, payload):
    import numpy as np
    c = config_for(folder)
    arr = preprocess(payload, c)
    started = time.perf_counter()
    if c.get("architecture"):
        from src.torch_backend import load_model, infer
        model = folder / "model.pth"
        network = load_model(str(model), model.stat().st_mtime_ns, c["architecture"])
        started = time.perf_counter()
        out = infer(network, arr)
    else:
        model = folder / "model.onnx"
        s = session(str(model), model.stat().st_mtime_ns)
        x = c.get("input_name") or s.get_inputs()[0].name
        y = c.get("output_name") or s.get_outputs()[0].name
        started = time.perf_counter()
        out = np.asarray(s.run([y], {x: arr})[0], dtype=float)
    elapsed = (time.perf_counter() - started) * 1000
    if out.shape not in ((1, 4), (4,)) or not np.isfinite(out).all():
        raise ValueError("Mô hình phải trả về bốn điểm hữu hạn cho một ảnh.")
    out = out.reshape(4)
    if c["output_type"] == "logits":
        out = np.exp(out - out.max())
        out /= out.sum()
    elif (out < 0).any() or (out > 1).any() or abs(out.sum() - 1) > .01:
        raise ValueError("Đầu ra xác suất không hợp lệ. Kiểm tra output_type.")
    ranked = sorted(zip(c["labels"], out.tolist()), key=lambda p: p[1], reverse=True)
    return {"mode": "real", "model": c.get("name") or folder.name, "inference_ms": round(elapsed, 2),
            "ranked": [{"label": k, "probability": v} for k, v in ranked]}


def _turbo_colormap(cam):
    """Map [0, 1] activation array to smooth blue->cyan->yellow->red RGB uint8."""
    import numpy as np
    t = np.clip(cam, 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    r = np.interp(t, stops, [16, 20, 96, 245, 220])
    g = np.interp(t, stops, [46, 150, 210, 185, 38])
    b = np.interp(t, stops, [120, 215, 130, 35, 38])
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def explain(folder, payload, class_idx=None):
    """Compute Grad-CAM heatmap PNG, blended overlay PNG, and prediction for a PyTorch model."""
    import numpy as np
    from PIL import Image

    c = config_for(folder)
    if not c.get("architecture"):
        raise ValueError("Grad-CAM chỉ hỗ trợ checkpoint PyTorch (.pth), không hỗ trợ ONNX.")
    arr = preprocess(payload, c)
    base_img = resized_image(payload, c).convert("RGB")
    from src.torch_backend import gradcam, load_model

    model = folder / "model.pth"
    network = load_model(str(model), model.stat().st_mtime_ns, c["architecture"])
    if class_idx is not None and not (0 <= int(class_idx) < len(c["labels"])):
        raise ValueError("class_idx phải nằm trong khoảng 0..3.")
    started = time.perf_counter()
    out, cam, used_idx, method_name = gradcam(network, arr, c["architecture"], class_idx=class_idx)
    elapsed = (time.perf_counter() - started) * 1000

    out = out.reshape(4)
    if c["output_type"] == "logits":
        out = np.exp(out - out.max())
        out /= out.sum()
    ranked = sorted(zip(c["labels"], out.tolist()), key=lambda p: p[1], reverse=True)

    rgb_heat = _turbo_colormap(cam)
    # Alpha scales smoothly so cold background stays transparent while hotspots glow clearly
    alpha = np.clip((cam - 0.12) / 0.88, 0.0, 1.0)
    alpha_u8 = (np.power(alpha, 0.85) * 230).astype(np.uint8)
    rgba_heat = np.dstack([rgb_heat, alpha_u8])
    heat_img = Image.fromarray(rgba_heat, mode="RGBA")

    base_arr = np.asarray(base_img, dtype=np.float32)
    blend_alpha = (alpha[..., None] * 0.58)
    overlay_arr = np.clip(base_arr * (1.0 - blend_alpha) + rgb_heat.astype(np.float32) * blend_alpha, 0, 255).astype(np.uint8)
    overlay_img = Image.fromarray(overlay_arr, mode="RGB")

    def to_png(im):
        buf = BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()

    return {
        "mode": "real",
        "model": c.get("name") or folder.name,
        "method": method_name,
        "target_index": used_idx,
        "target_label": c["labels"][used_idx],
        "explain_ms": round(elapsed, 2),
        "ranked": [{"label": k, "probability": v} for k, v in ranked],
        "heatmap_png": to_png(heat_img),
        "overlay_png": to_png(overlay_img),
        "preview_png": to_png(base_img),
    }


def demo_samples():
    """List curated local MRI sample images inside data/demo_samples (if present)."""
    if not DEMO_SAMPLES.is_dir():
        return []
    items = []
    meta_hints = {
        "glioma": ("Glioma · Axial", "Ảnh mẫu Test BRISC 2025 (512×512)"),
        "meningioma": ("Meningioma · Ca khó (00487)", "Swin-Tiny 100% đúng · ResNet50 đoán nhầm No Tumor"),
        "no_tumor": ("No Tumor · Coronal", "Ảnh mẫu không u (216×369)"),
        "pituitary": ("Pituitary · Sagittal", "Ảnh mẫu u tuyến yên (512×512)"),
    }
    for path in sorted(DEMO_SAMPLES.iterdir()):
        if not path.is_file() or path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        if not re.fullmatch(r"[A-Za-z0-9._-]+", path.name):
            continue
        low = path.name.lower()
        title, subtitle = path.stem, "Ảnh mẫu BRISC 2025"
        for key, (t, s) in meta_hints.items():
            if key in low:
                title, subtitle = t, s
                break
        items.append({"id": path.name, "title": title, "subtitle": subtitle, "bytes": path.stat().st_size})
    return items


def sample_payload(sample_id):
    if not re.fullmatch(r"[A-Za-z0-9._-]+", sample_id):
        raise ValueError("Tên ảnh mẫu không hợp lệ.")
    path = (DEMO_SAMPLES / sample_id).resolve()
    if path.parent != DEMO_SAMPLES.resolve() or not path.is_file():
        raise FileNotFoundError("Không tìm thấy ảnh mẫu.")
    return path.read_bytes(), "image/png" if path.suffix.lower() == ".png" else "image/jpeg"


def benchmarks():
    """Return full Pretrained vs. From Scratch benchmarks, learning curves, and dataset stats."""
    specs = [
        ("resnet50", "ResNet50", "resnet50"),
        ("efficientnet_b0", "EfficientNetB0", "efficientnet_b0"),
        ("swin", "Swin Transformer", "swin_tiny"),
    ]
    pretrained_rows, scratch_rows, histories = [], [], {}

    def summarize(path, model_id, display_name, mode_name):
        if not path.is_file():
            return None
        d = read_json(path)
        return {
            "id": model_id,
            "model": display_name,
            "mode": mode_name,
            "accuracy": d.get("accuracy"),
            "precision_macro": d.get("precision_macro"),
            "recall_macro": d.get("recall_macro"),
            "f1_macro": d.get("f1_macro"),
            "epochs_run": d.get("epochs_run"),
            "best_epoch": d.get("best_epoch"),
            "best_val_macro_f1": d.get("best_val_macro_f1"),
            "train_time_sec": d.get("train_time_sec"),
            "inference_ms_single": d.get("inference_ms_per_image_single"),
            "num_params_million": d.get("num_params_million"),
            "device": d.get("device", "Tesla T4"),
        }

    for model_id, display_name, report_key in specs:
        p_row = summarize(REPORTS / "pretrained" / report_key / f"{report_key}_metrics.json",
                          model_id, display_name, "pretrained")
        if p_row:
            pretrained_rows.append(p_row)
        s_row = summarize(REPORTS / "from_scratch" / report_key / f"{report_key}_metrics.json",
                          model_id, display_name, "from_scratch")
        if s_row:
            scratch_rows.append(s_row)
        h_path = REPORTS / "pretrained" / report_key / f"{report_key}_history.json"
        if h_path.is_file():
            raw_h = read_json(h_path)
            histories[model_id] = {
                "model": display_name,
                "best_epoch": p_row["best_epoch"] if p_row else None,
                "epochs": [
                    {
                        "epoch": e["epoch"],
                        "stage": e.get("stage", "full"),
                        "train_loss": round(float(e["train_loss"]), 4),
                        "val_loss": round(float(e["val_loss"]), 4),
                        "val_macro_f1": round(float(e["val_macro_f1"]), 4),
                    }
                    for e in raw_h
                ],
            }

    dataset = {
        "name": "BRISC 2025",
        "raw_total": 6000,
        "error_images": 0,
        "duplicates_removed": 170,
        "duplicates_md5": 50,
        "duplicates_phash": 120,
        "leakage_train_test_pairs": 105,
        "clean_total": 5830,
        "splits": {"train": 4118, "val": 727, "test": 985},
        "imbalance_ratio_train": 1.356,
        "leakage_ablation": {
            "model": "ResNet50",
            "before_dedup_acc": 0.9870,
            "before_dedup_f1": 0.9883,
            "after_dedup_acc": 0.9543,
            "after_dedup_f1": 0.9465,
            "inflation_pp": 3.27,
        },
        "classes": [
            {"label": "Glioma", "raw": 1401, "dup": 4, "train": 972, "val": 172, "test": 253, "weight": 1.0592},
            {"label": "Meningioma", "raw": 1635, "dup": 129, "train": 1030, "val": 182, "test": 294, "weight": 0.9995},
            {"label": "No Tumor", "raw": 1207, "dup": 13, "train": 898, "val": 158, "test": 138, "weight": 1.1464},
            {"label": "Pituitary Tumor", "raw": 1757, "dup": 24, "train": 1218, "val": 215, "test": 300, "weight": 0.8452},
        ],
    }
    return {
        "pretrained": pretrained_rows,
        "from_scratch": scratch_rows,
        "histories": histories,
        "dataset": dataset,
        "label_meta": LABEL_META,
    }


def metrics(folder):
    d = read_json(folder / "metrics.json")
    m = d["confusion_matrix"]
    order = d["labels"]
    if (sorted(order) != sorted(LABELS) or len(m) != 4 or any(
            len(row) != 4 or any(type(v) is not int or v < 0 for v in row) for row in m)):
        raise ValueError("Ma trận cần 4 hàng, 4 cột và các số đếm không âm.")
    if not str(d.get("test_set_id") or "").strip():
        raise ValueError("Thiếu test_set_id.")
    m = [[m[order.index(a)][order.index(b)] for b in LABELS] for a in LABELS]
    n = sum(map(sum, m))
    if not n:
        raise ValueError("Tập đánh giá rỗng.")
    ratio = lambda a, b: a / b if b else 0
    pr = [ratio(m[i][i], sum(r[i] for r in m)) for i in range(4)]
    re_ = [ratio(m[i][i], sum(m[i])) for i in range(4)]
    f1 = [ratio(2 * p * r, p + r) for p, r in zip(pr, re_)]
    per_class = [
        {"label": LABELS[i], "precision": pr[i], "recall": re_[i], "f1": f1[i], "support": sum(m[i])}
        for i in range(4)
    ]
    result = {
        "labels": LABELS,
        "confusion_matrix": m,
        "test_set_id": d["test_set_id"],
        "samples": n,
        "scores": {
            "Accuracy": sum(m[i][i] for i in range(4)) / n,
            "Precision Macro": sum(pr) / 4,
            "Recall Macro": sum(re_) / 4,
            "F1-Score Macro": sum(f1) / 4,
        },
        "per_class": per_class,
    }
    efficiency = {}
    for key in ("train_time_sec", "inference_ms_per_image_single", "inference_ms_per_image_batched",
                "num_params_million", "epochs_run", "best_epoch", "device", "training_mode"):
        if key in d and d[key] is not None:
            efficiency[key] = d[key]
    if efficiency:
        result["efficiency"] = efficiency
    return result


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, mime="application/json; charset=utf-8"):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ("/", "/integration.js", "/styles.css"):
            file = "index.html" if path == "/" else path.lstrip("/")
            mime = "text/html" if path == "/" else "text/css" if path.endswith(".css") else "text/javascript"
            return self.respond(200, (WEB / file).read_bytes(), mime + "; charset=utf-8")
        if path == "/api/models":
            return self.respond(200, {"models": registry()})
        match = re.fullmatch(r"/api/metrics/([a-zA-Z0-9_-]+)", path)
        if match:
            try:
                return self.respond(200, metrics(MODELS / match[1]))
            except FileNotFoundError:
                return self.respond(404, {"error": "Chưa có kết quả đánh giá cho mô hình này."})
            except (OSError, ValueError, KeyError, TypeError):
                return self.respond(422, {"error": "File đánh giá không đúng định dạng."})
        return self.respond(404, {"error": "Không tìm thấy trang."})

    def do_POST(self):
        match = re.fullmatch(r"/api/predict/([a-zA-Z0-9_-]+)", urlsplit(self.path).path)
        if not match:
            return self.respond(404, {"error": "Không tìm thấy chức năng."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            return self.respond(413, {"error": "Ảnh phải có dung lượng từ 1 byte đến 10 MB."})
        folder = MODELS / match[1]
        entry = next((m for m in registry() if m["id"] == match[1]), None)
        if not entry or not entry["ready"]:
            return self.respond(409, {"error": entry["error"] if entry else "Chưa tìm thấy mô hình."})
        try:
            self.connection.settimeout(15)
            return self.respond(200, predict(folder, self.rfile.read(length)))
        except ImportError:
            return self.respond(503, {"error": "Thiếu thư viện suy luận. Cài requirements.txt trước."})
        except Exception as exc:
            print(f"Inference failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return self.respond(422, {"error": "Dự đoán thất bại. Kiểm tra ảnh, file ONNX và cấu hình; xem log máy chủ."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--check-models", action="store_true", help="Kiểm tra các gói mô hình và thoát")
    parser.add_argument("--verify-models", action="store_true", help="Chạy thử từng mô hình bằng ảnh tổng hợp")
    parser.add_argument("--verify-ready", action="store_true", help="Chạy thử các mô hình đã có file trọng số")
    args = parser.parse_args()
    if args.check_models or args.verify_models or args.verify_ready:
        entries = registry()
        if not entries:
            print("Chưa có gói mô hình trong models/.")
        passed = bool(entries)
        ready_count = 0
        for entry in entries:
            error = entry.get("error")
            if (args.verify_models or args.verify_ready) and entry["ready"]:
                ready_count += 1
                try:
                    from PIL import Image
                    buffer = BytesIO()
                    Image.new("RGB", (32, 32), color=(127, 127, 127)).save(buffer, "PNG")
                    predict(MODELS / entry["id"], buffer.getvalue())
                except Exception as exc:
                    error = f"Chạy thử thất bại: {exc}"
            if args.verify_ready:
                if entry["ready"]:
                    passed &= not error
            else:
                passed &= not error
            status = "Chạy thử mô hình thành công" if (args.verify_models or args.verify_ready) else "Đủ file và cấu hình hợp lệ"
            print(f'{entry["id"]}: {error or status}')
        if args.verify_ready and ready_count == 0:
            passed = False
        sys.exit(0 if passed else 1)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"NeuroScan: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()
