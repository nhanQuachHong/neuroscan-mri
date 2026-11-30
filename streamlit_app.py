"""NeuroScan Streamlit demo: full proposal-aligned MRI brain tumor classification app with Grad-CAM XAI."""
from hashlib import sha256
from io import BytesIO
import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

from src.app import (
    LABEL_META,
    LABELS,
    MAX_BYTES,
    MODELS,
    REPORTS,
    benchmarks,
    config_for,
    demo_samples,
    explain,
    metrics,
    predict,
    registry,
    resized_image,
    sample_payload,
)

DUMMY_MODELS = ("Swin Transformer", "EfficientNetB0", "ResNet50")
DEMO = "Minh họa (dummy)"
REAL = "Mô hình thật"
HISTORY_MAP = {
    "resnet50": REPORTS / "pretrained/resnet50/resnet50_history.json",
    "efficientnet_b0": REPORTS / "pretrained/efficientnet_b0/efficientnet_b0_history.json",
    "swin": REPORTS / "pretrained/swin_tiny/swin_tiny_history.json",
}
TEAM_MEMBERS = [
    {"Thành viên": "Đinh Văn Son", "MSSV": "23130277", "Vai trò chính": "EDA, làm sạch 170 ảnh trùng, split.csv, đánh giá"},
    {"Thành viên": "Lâm Minh Trí", "MSSV": "22130296", "Vai trò chính": "Pipeline tiền xử lý & huấn luyện, tổng hợp báo cáo"},
    {"Thành viên": "Nguyễn Văn Phúc", "MSSV": "23130247", "Vai trò chính": "Huấn luyện & phân tích ResNet50 (Pretrained & Scratch)"},
    {"Thành viên": "Nguyễn Nhã Trân", "MSSV": "23130343", "Vai trò chính": "Huấn luyện & phân tích EfficientNetB0 (Pretrained & Scratch)"},
    {"Thành viên": "Lâm Hữu Lợi", "MSSV": "23130176", "Vai trò chính": "Huấn luyện & phân tích Swin Transformer (Pretrained & Scratch)"},
    {"Thành viên": "Quách Hồng Nhân", "MSSV": "23130216", "Vai trò chính": "Ứng dụng NeuroScan MRI (Streamlit, FastAPI), kiểm thử parity"},
]

st.set_page_config(
    page_title="NeuroScan · MRI Research Studio",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .ns-hero {
        background: linear-gradient(135deg, #ffffff 0%, #eaf5f6 100%);
        border: 1px solid #d5e5e8;
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }
    .ns-hero h1 {
        font-size: 1.75rem;
        margin: 0 0 4px 0;
        color: #102e42;
    }
    .ns-hero p {
        margin: 0;
        color: #466071;
        font-size: 0.95rem;
    }
    .ns-diag {
        border-radius: 12px;
        padding: 14px 16px;
        border: 1px solid #cce3e6;
        background: #ffffff;
        margin-bottom: 12px;
    }
    .ns-diag.normal {
        border-left: 5px solid #0f8a5f;
        background: #f3fbf7;
    }
    .ns-diag.tumor {
        border-left: 5px solid #087f83;
        background: #f4fafb;
    }
    .ns-diag-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: #102e42;
        margin-bottom: 4px;
    }
    .ns-badge {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-left: 8px;
        vertical-align: middle;
    }
    .ns-badge.high { background: #d9f4ea; color: #0b6b49; }
    .ns-badge.mid  { background: #fef3c7; color: #92400e; }
    .ns-badge.low  { background: #fee2e2; color: #991b1b; }
    .ns-colorbar {
        height: 10px;
        border-radius: 999px;
        background: linear-gradient(90deg, #102e78 0%, #1496d7 25%, #60d282 50%, #f5b923 75%, #dc2626 100%);
        margin: 6px 0 4px 0;
    }
    .ns-colorbar-labels {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: #4b6576;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="ns-hero">
      <h1>NeuroScan · Phân loại ảnh MRI não (BRISC 2025)</h1>
      <p>So sánh 3 kiến trúc <b>Swin Transformer</b> · <b>EfficientNetB0</b> · <b>ResNet50</b> trên 5.830 ảnh sạch (4 lớp: Glioma, Meningioma, Pituitary Tumor, No Tumor) tích hợp giải thích trực quan <b>Grad-CAM</b>.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def sample_bytes():
    im = Image.new("L", (224, 224), 16)
    draw = ImageDraw.Draw(im)
    for offset in range(0, 72, 9):
        draw.ellipse((23 + offset, 10 + offset, 201 - offset, 196 - offset),
                     outline=65 + offset, width=2)
    draw.text((35, 205), "HINH MO PHONG - KHONG PHAI MRI", fill=220)
    buffer = BytesIO()
    im.save(buffer, format="PNG")
    return buffer.getvalue()


def dummy_prediction(model, payload):
    seed = int.from_bytes(sha256(model.encode() + payload).digest()[:8], "big")
    p = np.random.default_rng(seed).dirichlet(np.ones(4) * 0.8)
    return {
        "mode": "dummy",
        "model": model,
        "inference_ms": round(float(np.random.default_rng(seed).uniform(8, 25)), 2),
        "ranked": sorted(
            [{"label": name, "probability": float(score)} for name, score in zip(LABELS, p)],
            key=lambda r: r["probability"],
            reverse=True,
        ),
    }


def dummy_metrics(model):
    offset = DUMMY_MODELS.index(model)
    diag, n = 92 - offset * 4, 100
    m = [[diag if i == j else n - diag if j == (i + 1) % 4 else 0
          for j in range(4)] for i in range(4)]
    per_class = [
        {"label": LABELS[i], "precision": diag / n, "recall": diag / n, "f1": diag / n, "support": n}
        for i in range(4)
    ]
    return {
        "labels": LABELS,
        "confusion_matrix": m,
        "test_set_id": "Ví dụ giả lập",
        "samples": 400,
        "scores": dict.fromkeys(("Accuracy", "Precision Macro", "Recall Macro", "F1-Score Macro"), diag / n),
        "per_class": per_class,
    }


def read_image(payload):
    if not 0 < len(payload) <= MAX_BYTES:
        raise ValueError("Ảnh phải có dung lượng tối đa 10 MB.")
    with Image.open(BytesIO(payload)) as im:
        if im.format not in ("JPEG", "PNG") or im.width * im.height > 20_000_000:
            raise ValueError("Chỉ hỗ trợ JPG/PNG tối đa 20 triệu pixel.")
        return ImageOps.exif_transpose(im).convert("RGB")


def blend_gradcam(preview_png, heatmap_png, opacity_pct):
    base = np.asarray(Image.open(BytesIO(preview_png)).convert("RGB"), dtype=np.float32)
    heat = np.asarray(Image.open(BytesIO(heatmap_png)).convert("RGBA"), dtype=np.float32)
    alpha = (heat[..., 3:4] / 255.0) * (float(opacity_pct) / 100.0)
    blended = np.clip(base * (1.0 - alpha) + heat[..., :3] * alpha, 0, 255).astype(np.uint8)
    im = Image.fromarray(blended, mode="RGB")
    buf = BytesIO()
    im.save(buf, format="PNG")
    return im, buf.getvalue()


def confidence_badge(prob):
    if prob >= 0.85:
        return "Độ tin cậy cao", "high"
    if prob >= 0.60:
        return "Độ tin cậy trung bình", "mid"
    return "Độ tin cậy thấp · Cần kiểm tra", "low"


def label_with_vi(label):
    meta = LABEL_META.get(label)
    return f"{label} ({meta['vi']})" if meta else label


def confusion_heatmap(data):
    labels = list(data["labels"])
    matrix = data["confusion_matrix"]
    rows = []
    for i, actual in enumerate(labels):
        row_sum = sum(matrix[i]) or 1
        for j, pred in enumerate(labels):
            count = matrix[i][j]
            rate = count / row_sum
            rows.append({
                "Nhãn thực": actual,
                "Nhãn dự đoán": pred,
                "Số ảnh": count,
                "Tỷ lệ": rate,
                "Hiển thị": f"{count}\n({rate:.1%})",
            })
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Nhãn dự đoán:N", sort=labels, title="Nhãn dự đoán"),
        y=alt.Y("Nhãn thực:N", sort=labels, title="Nhãn thực"),
    )
    rects = base.mark_rect(cornerRadius=4, stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color("Tỷ lệ:Q", scale=alt.Scale(scheme="tealblues", domain=[0, 1]), legend=alt.Legend(format="%")),
        tooltip=["Nhãn thực", "Nhãn dự đoán", "Số ảnh", alt.Tooltip("Tỷ lệ:Q", format=".2%")],
    )
    text = base.mark_text(fontSize=12, fontWeight="bold", lineBreak="\n").encode(
        text="Hiển thị:N",
        color=alt.condition(alt.datum["Tỷ lệ"] > 0.55, alt.value("white"), alt.value("#102e42")),
    )
    return (rects + text).properties(height=360)


def load_history(model_id):
    path = HISTORY_MAP.get(model_id)
    if path and path.is_file():
        return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
    return None


real_entries = registry()
real_ready_count = sum(1 for m in real_entries if m["ready"])
default_index = 1 if real_ready_count > 0 else 0
bench_data = benchmarks()
local_sample_list = demo_samples()

with st.sidebar:
    st.header("Cấu hình hệ thống")
    mode = st.radio("Chế độ chạy", (DEMO, REAL), index=default_index)
    if mode == REAL:
        st.caption(f"Checkpoint sẵn sàng: **{real_ready_count}/{len(real_entries)}**")
        for item in real_entries:
            if item["ready"]:
                st.success(f"{item['name']}: Sẵn sàng")
            else:
                st.warning(f"{item['name']}: {item['error']}")
    else:
        st.info("Chế độ minh họa dùng điểm giả lập, không cần checkpoint.")
    st.divider()
    st.markdown("**Thông số dự án**")
    st.caption(
        "• Dữ liệu: BRISC 2025 (5.830 ảnh sạch)\n"
        "• Chia tập: 4.118 Train / 727 Val / 985 Test\n"
        "• Đỉnh cao: Swin-Tiny 97,56% Acc · 97,24% F1\n"
        "• XAI: Grad-CAM thời gian thực trên PyTorch"
    )
    st.divider()
    st.caption("Chỉ phục vụ mục đích nghiên cứu & đồ án học tập, không thay thế chẩn đoán y khoa.")

entries = real_entries if mode == REAL else [
    {"id": name, "name": name, "ready": True} for name in DUMMY_MODELS
]
lookup = {m["id"]: m["name"] for m in entries}
available = [m["id"] for m in entries if m["ready"]]
default_model_idx = available.index("swin") if "swin" in available else 0

if mode == REAL and not available:
    st.warning("Chưa có mô hình sẵn sàng. Thêm `model.pth` hoặc `model.onnx` và `model_config.json` vào `models/`.")

tab_predict, tab_compare, tab_eval, tab_data = st.tabs([
    "1. Phân tích & Grad-CAM",
    "2. So sánh 3 mô hình",
    "3. Đánh giá & Đối chứng",
    "4. Dữ liệu & Quy trình",
])

with tab_predict:
    left, right = st.columns([1.05, 1.05], gap="large")
    with left:
        st.subheader("Bước 1 · Chọn ảnh MRI & tiền xử lý")
        upload = st.file_uploader("Tải ảnh MRI não (JPG, PNG · tối đa 10 MB)", type=["jpg", "jpeg", "png"])
        sample_choice_id = None
        sample_choice_label = None
        if mode == REAL and upload is None and local_sample_list:
            st.caption("Hoặc chọn nhanh 1 trong 4 ảnh MRI Test BRISC 2025 (lưu cục bộ):")
            btn_cols = st.columns(2)
            for idx, item in enumerate(local_sample_list):
                is_active = st.session_state.get("selected_sample_id") == item["id"]
                btn_type = "primary" if is_active else "secondary"
                with btn_cols[idx % 2]:
                    if st.button(
                        item["title"],
                        key=f"preset_{item['id']}",
                        help=item["subtitle"],
                        type=btn_type,
                        width="stretch",
                    ):
                        st.session_state["selected_sample_id"] = item["id"]
                        st.rerun()
            sample_choice_id = st.session_state.get("selected_sample_id")
            matched = next((s for s in local_sample_list if s["id"] == sample_choice_id), None)
            if matched:
                sample_choice_label = f"{matched['title']} — {matched['subtitle']}"
                st.caption(f"Đang chọn mẫu: **{sample_choice_label}**")

        use_sample = st.checkbox("Dùng hình mô phỏng") if mode == DEMO and upload is None else False
        payload = None
        if upload is not None:
            payload = upload.getvalue()
        elif sample_choice_id is not None:
            try:
                payload, _ = sample_payload(sample_choice_id)
            except (FileNotFoundError, ValueError):
                payload = None
        elif use_sample:
            payload = sample_bytes()

        selected_model = st.selectbox(
            "Chọn mô hình phân loại",
            available,
            index=default_model_idx if available else None,
            format_func=lookup.get,
            disabled=not available,
        )
        enable_gradcam = False
        if mode == REAL and selected_model:
            enable_gradcam = st.checkbox(
                "Tạo bản đồ giải thích Grad-CAM (XAI)",
                value=True,
                help="Hiển thị vùng giải phẫu ảnh hưởng lớn nhất tới quyết định của mô hình PyTorch.",
            )

        img = None
        cfg = None
        if payload is not None:
            try:
                img = read_image(payload)
                c_orig, c_pre = st.columns(2)
                with c_orig:
                    st.image(img, caption=f"Ảnh gốc ({img.width} × {img.height} px)", width=250)
                cfg = config_for(MODELS / selected_model) if mode == REAL and selected_model else None
                size = cfg["size"] if cfg else [224, 224]
                method = cfg["resize"] if cfg else "bilinear"
                preview_img = resized_image(payload, cfg) if cfg else img.resize(
                    size, getattr(Image.Resampling, method.upper()))
                with c_pre:
                    st.image(preview_img, caption=f"Sau tiền xử lý ({size[0]} × {size[1]} px)", width=250)
                if cfg:
                    st.caption(
                        f"Tiền xử lý: RGB {cfg['channels']} kênh · Resize {cfg['resize']} · "
                        f"Chuẩn hóa ImageNet mean={cfg['mean']}, std={cfg['std']} · Layout {cfg['layout']}"
                    )
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                img = None
                st.error(f"Không xử lý được ảnh: {exc}")

    def run_model(key):
        return dummy_prediction(key, payload) if mode == DEMO else predict(MODELS / key, payload)

    def context(keys):
        return mode, tuple(keys), sha256(payload or b"").hexdigest()

    with right:
        st.subheader("Bước 2 · Kết quả dự đoán & Grad-CAM")
        current = context([selected_model])
        btn_label = "Chạy dự đoán & Grad-CAM" if (mode == REAL and enable_gradcam) else "Chạy dự đoán"
        if st.button(btn_label, type="primary", width="stretch",
                     disabled=img is None or not selected_model):
            st.session_state.pop("prediction", None)
            st.session_state.pop("gradcam", None)
            try:
                res = run_model(selected_model)
                st.session_state.prediction = current, res
                if mode == REAL and enable_gradcam and cfg and cfg.get("architecture"):
                    with st.spinner("Đang tính bản đồ giải thích Grad-CAM..."):
                        st.session_state.gradcam = current, explain(MODELS / selected_model, payload)
            except Exception as exc:
                st.error(f"Không chạy được mô hình: {exc}")

        saved = st.session_state.get("prediction")
        if saved and saved[0] == current and img is not None:
            res = saved[1]
            top = res["ranked"]
            top_label = top[0]["label"]
            top_prob = top[0]["probability"]
            meta = LABEL_META.get(top_label, {"vi": top_label, "severity": "tumor", "note": ""})
            badge_text, badge_cls = confidence_badge(top_prob)

            st.markdown(
                f"""
                <div class="ns-diag {meta['severity']}">
                  <div class="ns-diag-title">
                    {top_label} — {meta['vi']}
                    <span class="ns-badge {badge_cls}">{badge_text}</span>
                  </div>
                  <div style="font-size:0.9rem;color:#3d5666;">{meta['note']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns([1.3, 1, 1])
            m1.metric("Mô hình", res.get("model", lookup.get(selected_model, "")))
            m2.metric("Độ tin cậy Top-1", f"{top_prob:.2%}")
            m3.metric("Thời gian suy luận", f"{res.get('inference_ms', 0):.2f} ms")

            st.markdown("**Top-3 kết quả có xác suất cao nhất**")
            for rank_idx, item in enumerate(top[:3], start=1):
                st.progress(
                    item["probability"],
                    text=f"#{rank_idx} {label_with_vi(item['label'])} · {item['probability']:.2%}",
                )

            saved_cam = st.session_state.get("gradcam")
            if saved_cam and saved_cam[0] == current:
                exp = saved_cam[1]
                st.divider()
                st.markdown(f"**Giải thích trực quan · {exp['method']}**")
                st.caption(
                    f"Lớp mục tiêu: **{label_with_vi(exp['target_label'])}** · "
                    f"Thời gian tạo bản đồ: **{exp['explain_ms']:.1f} ms**"
                )
                opacity_pct = st.slider(
                    "Độ mờ lớp nhiệt Grad-CAM (%)",
                    min_value=0,
                    max_value=100,
                    value=68,
                    step=2,
                    key="gradcam_opacity",
                )
                blended_img, blended_png = blend_gradcam(exp["preview_png"], exp["heatmap_png"], opacity_pct)
                g1, g2 = st.columns(2)
                with g1:
                    st.image(exp["preview_png"], caption="Ảnh chuẩn hóa 224×224", width=230)
                with g2:
                    st.image(blended_img, caption=f"Lớp phủ Grad-CAM ({opacity_pct}%)", width=230)
                st.markdown(
                    '<div class="ns-colorbar"></div>'
                    '<div class="ns-colorbar-labels"><span>Ít ảnh hưởng</span><span>Mức trung bình</span><span>Vùng trọng tâm (nóng)</span></div>',
                    unsafe_allow_html=True,
                )
                dl1, dl2 = st.columns(2)
                with dl1:
                    st.download_button(
                        "Tải kết quả (JSON)",
                        data=json.dumps(res, ensure_ascii=False, indent=2),
                        file_name=f"neuroscan_{selected_model}.json",
                        mime="application/json",
                        width="stretch",
                    )
                with dl2:
                    st.download_button(
                        "Tải ảnh Grad-CAM (PNG)",
                        data=blended_png,
                        file_name=f"neuroscan_gradcam_{selected_model}.png",
                        mime="image/png",
                        width="stretch",
                    )
            else:
                if mode == DEMO:
                    st.caption("Chuyển sang **Mô hình thật** (PyTorch) để tạo bản đồ nhiệt giải thích Grad-CAM.")
                st.download_button(
                    "Tải kết quả (JSON)",
                    data=json.dumps(res, ensure_ascii=False, indent=2),
                    file_name=f"neuroscan_{selected_model}.json",
                    mime="application/json",
                )

            with st.expander("Xem xác suất đầy đủ 4 lớp"):
                st.dataframe(
                    pd.DataFrame([
                        {
                            "Hạng": idx,
                            "Lớp": r["label"],
                            "Tên tiếng Việt": LABEL_META.get(r["label"], {}).get("vi", ""),
                            "Xác suất": f"{r['probability']:.2%}",
                        }
                        for idx, r in enumerate(top, start=1)
                    ]),
                    hide_index=True,
                    width="stretch",
                )
        else:
            st.info(
                "Chọn 1 ảnh MRI mẫu hoặc tải ảnh ở bên trái, sau đó nhấn **"
                + btn_label
                + "** để xem phân loại 4 lớp và vùng chú ý Grad-CAM."
            )

with tab_compare:
    st.subheader("So sánh dự đoán giữa các mô hình trên cùng một ảnh")
    if img is not None:
        c_thumb, c_ctrl = st.columns([0.35, 1.65])
        with c_thumb:
            st.image(img, caption="Ảnh đang đối chiếu", width=150)
        with c_ctrl:
            selection = st.multiselect(
                "Chọn các mô hình so sánh (tối đa 3)",
                available,
                default=available[:3],
                max_selections=3,
                format_func=lookup.get,
            )
            run_cmp = st.button("Chạy so sánh trên cùng ảnh", type="primary", disabled=not selection)
    else:
        selection = st.multiselect(
            "Chọn các mô hình so sánh (tối đa 3)",
            available,
            default=available[:3],
            max_selections=3,
            format_func=lookup.get,
        )
        run_cmp = st.button("Chạy so sánh trên cùng ảnh", type="primary", disabled=True)

    cmp_key = context(selection)
    if run_cmp and img is not None:
        rows, raw_results = [], []
        for item in selection:
            try:
                res = run_model(item)
                raw_results.append(res)
                ranked = res["ranked"]
                rows.append({
                    "Mô hình": lookup[item],
                    "Top-1 dự đoán": label_with_vi(ranked[0]["label"]),
                    "Độ tin cậy": f"{ranked[0]['probability']:.2%}",
                    "Top-2": f"{ranked[1]['label']} ({ranked[1]['probability']:.1%})",
                    "Thời gian (ms)": f"{res.get('inference_ms', 0):.2f}",
                    "Trạng thái": "Thành công",
                })
            except Exception as exc:
                rows.append({
                    "Mô hình": lookup[item],
                    "Top-1 dự đoán": "—",
                    "Độ tin cậy": "—",
                    "Top-2": "—",
                    "Thời gian (ms)": "—",
                    "Trạng thái": str(exc),
                })
        st.session_state.comparison = cmp_key, rows, raw_results

    saved_cmp = st.session_state.get("comparison")
    if saved_cmp and saved_cmp[0] == cmp_key and img is not None:
        _, rows, raw_results = saved_cmp
        if len(raw_results) >= 2:
            top1_set = {r["ranked"][0]["label"] for r in raw_results}
            if len(top1_set) == 1:
                agreed = next(iter(top1_set))
                st.success(
                    f"Đồng thuận hoàn toàn ({len(raw_results)}/{len(raw_results)} mô hình): "
                    f"Cùng dự đoán **{label_with_vi(agreed)}**."
                )
            else:
                summary = " · ".join(
                    f"**{r['model']}** → {r['ranked'][0]['label']} ({r['ranked'][0]['probability']:.1%})"
                    for r in raw_results
                )
                st.warning(
                    f"Các mô hình chưa đồng thuận — cần đối chiếu Grad-CAM hoặc chuyên môn: {summary}"
                )
        st.dataframe(rows, hide_index=True, width="stretch")
        if raw_results:
            prob_rows = []
            for res in raw_results:
                for item in res["ranked"]:
                    prob_rows.append({
                        "Mô hình": res["model"],
                        "Lớp": item["label"],
                        "Xác suất": item["probability"],
                    })
            chart = alt.Chart(pd.DataFrame(prob_rows)).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("Lớp:N", sort=list(LABELS)),
                y=alt.Y("Xác suất:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Mô hình:N", scale=alt.Scale(range=["#087f83", "#102e42", "#e07a2f"])),
                xOffset="Mô hình:N",
                tooltip=["Mô hình", "Lớp", alt.Tooltip("Xác suất:Q", format=".2%")],
            ).properties(height=320, title="Phân bố xác suất 4 lớp giữa các mô hình")
            st.altair_chart(chart, width="stretch")
    else:
        st.caption("Chọn ảnh MRI ở Tab 1 rồi nhấn **Chạy so sánh trên cùng ảnh** để đối chiếu các mô hình sẵn sàng.")

with tab_eval:
    st.subheader("1. Tổng hợp hiệu suất & hiệu quả tính toán trên tập Test (985 ảnh sạch)")
    overview_rows = []
    chart_rows = []
    for item in entries:
        try:
            d = dummy_metrics(item["id"]) if mode == DEMO else metrics(MODELS / item["id"])
        except (FileNotFoundError, ValueError, TypeError, OSError, KeyError):
            continue
        eff = d.get("efficiency", {})
        mode_tag = {"pretrained": "Pretrained", "from_scratch": "From scratch"}.get(
            eff.get("training_mode"), "—"
        )
        overview_rows.append({
            "Mô hình": item["name"],
            "Chế độ train": mode_tag,
            "Tập Test": d["test_set_id"],
            "Accuracy": f"{d['scores']['Accuracy']:.2%}",
            "Precision Macro": f"{d['scores']['Precision Macro']:.2%}",
            "Recall Macro": f"{d['scores']['Recall Macro']:.2%}",
            "Macro F1-Score": f"{d['scores']['F1-Score Macro']:.2%}",
            "Thời gian train": f"{eff['train_time_sec'] / 60:.1f} phút" if "train_time_sec" in eff else "—",
            "Dự đoán (T4, batch=1)": f"{eff['inference_ms_per_image_single']:.2f} ms" if "inference_ms_per_image_single" in eff else "—",
            "Tham số": f"{eff['num_params_million']:.2f}M" if "num_params_million" in eff else "—",
        })
        chart_rows.append({
            "Mô hình": item["name"],
            "Accuracy": d["scores"]["Accuracy"],
            "Macro F1": d["scores"]["F1-Score Macro"],
            "Train (phút)": eff.get("train_time_sec", 0) / 60 if "train_time_sec" in eff else None,
            "Latency (ms)": eff.get("inference_ms_per_image_single"),
        })

    if overview_rows:
        st.dataframe(overview_rows, hide_index=True, width="stretch")
        cdf = pd.DataFrame(chart_rows)
        c1, c2 = st.columns(2)
        with c1:
            melted = cdf.melt(id_vars=["Mô hình"], value_vars=["Accuracy", "Macro F1"],
                              var_name="Chỉ số", value_name="Giá trị")
            score_chart = alt.Chart(melted).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("Mô hình:N"),
                y=alt.Y("Giá trị:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Chỉ số:N", scale=alt.Scale(range=["#087f83", "#102e42"])),
                xOffset="Chỉ số:N",
                tooltip=["Mô hình", "Chỉ số", alt.Tooltip("Giá trị:Q", format=".2%")],
            ).properties(height=280, title="Accuracy & Macro F1 trên tập Test")
            st.altair_chart(score_chart, width="stretch")
        with c2:
            if cdf["Latency (ms)"].notna().any():
                lat_chart = alt.Chart(cdf.dropna(subset=["Latency (ms)"])).mark_bar(
                    cornerRadiusTopLeft=3, cornerRadiusTopRight=3, color="#12aca2"
                ).encode(
                    x=alt.X("Mô hình:N"),
                    y=alt.Y("Latency (ms):Q", title="Thời gian dự đoán batch=1 (ms/ảnh, T4)"),
                    tooltip=["Mô hình", alt.Tooltip("Latency (ms):Q", format=".2f"),
                             alt.Tooltip("Train (phút):Q", format=".1f")],
                ).properties(height=280, title="Thời gian dự đoán trung bình (ms/ảnh, thấp hơn = nhanh hơn)")
                st.altair_chart(lat_chart, width="stretch")
            else:
                st.info("Chuyển sang **Mô hình thật** để xem biểu đồ thời gian huấn luyện và độ trễ suy luận.")

    if mode == REAL and bench_data["pretrained"] and bench_data["from_scratch"]:
        st.divider()
        st.subheader("2. Đối chứng Transfer Learning (Pretrained) vs. Train From Scratch (tối đa 60 epoch)")
        pre_map = {r["id"]: r for r in bench_data["pretrained"]}
        scr_map = {r["id"]: r for r in bench_data["from_scratch"]}
        ablation_rows = []
        ablation_chart_rows = []
        for mid in ("swin", "efficientnet_b0", "resnet50"):
            p, s = pre_map.get(mid), scr_map.get(mid)
            if not p or not s:
                continue
            diff_pp = (p["accuracy"] - s["accuracy"]) * 100
            ablation_rows.append({
                "Mô hình": p["model"],
                "Pretrained Acc / F1": f"{p['accuracy']:.2%} / {p['f1_macro']:.2%}",
                "Pretrained Train": f"{p['train_time_sec'] / 60:.1f} phút ({p['best_epoch']}/{p['epochs_run']} ep)",
                "From Scratch Acc / F1": f"{s['accuracy']:.2%} / {s['f1_macro']:.2%}",
                "From Scratch Train": f"{s['train_time_sec'] / 60:.1f} phút ({s['best_epoch']}/{s['epochs_run']} ep)",
                "Chênh lệch Acc": f"+{diff_pp:.2f} điểm %",
            })
            ablation_chart_rows.append({"Mô hình": p["model"], "Chế độ": "Pretrained (≤30 ep)", "Accuracy": p["accuracy"]})
            ablation_chart_rows.append({"Mô hình": p["model"], "Chế độ": "From Scratch (≤60 ep)", "Accuracy": s["accuracy"]})

        ab1, ab2 = st.columns([1.2, 1])
        with ab1:
            st.dataframe(ablation_rows, hide_index=True, width="stretch")
            st.caption(
                "• **Swin Transformer** phụ thuộc mạnh nhất vào Transfer Learning (**+27,10 điểm %**) do thiếu thiên kiến quy nạp không gian cục bộ của CNN.\n"
                "• **ResNet50** khi huấn luyện từ đầu đủ 60 epoch bám sát Pretrained (**95,13% vs 95,43%**) nhưng tốn thời gian train gấp **5,1 lần** (35,8 vs 7,0 phút)."
            )
        with ab2:
            ab_df = pd.DataFrame(ablation_chart_rows)
            ab_chart = alt.Chart(ab_df).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("Mô hình:N", sort=["Swin Transformer", "EfficientNetB0", "ResNet50"]),
                y=alt.Y("Accuracy:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Chế độ:N", scale=alt.Scale(range=["#087f83", "#d97706"])),
                xOffset="Chế độ:N",
                tooltip=["Mô hình", "Chế độ", alt.Tooltip("Accuracy:Q", format=".2%")],
            ).properties(height=270, title="So sánh Accuracy: Pretrained vs. From Scratch")
            st.altair_chart(ab_chart, width="stretch")

    st.divider()
    st.subheader("3. Chi tiết Confusion Matrix, chỉ số từng lớp & Learning Curves")
    eval_keys = list(lookup)
    default_eval_idx = eval_keys.index("swin") if "swin" in eval_keys else 0
    eval_key = st.selectbox(
        "Chọn mô hình xem chi tiết",
        eval_keys,
        index=default_eval_idx if eval_keys else None,
        format_func=lookup.get,
        disabled=not eval_keys,
    )
    if eval_key:
        try:
            data = dummy_metrics(eval_key) if mode == DEMO else metrics(MODELS / eval_key)
        except FileNotFoundError:
            st.info("Chưa có `metrics.json` cho mô hình này.")
        except (ValueError, TypeError, OSError, KeyError) as exc:
            st.error(f"Không đọc được dữ liệu đánh giá: {exc}")
        else:
            st.caption(f"{data['test_set_id']} · {data['samples']} ảnh Test")
            for col, (label, value) in zip(st.columns(4), data["scores"].items()):
                col.metric(label, f"{value:.2%}")
            eff = data.get("efficiency", {})
            if eff:
                e1, e2, e3, e4 = st.columns(4)
                e1.metric("Thời gian train", f"{eff['train_time_sec'] / 60:.1f} phút" if "train_time_sec" in eff else "—")
                e2.metric("Dự đoán (batch=1)", f"{eff['inference_ms_per_image_single']:.2f} ms" if "inference_ms_per_image_single" in eff else "—")
                e3.metric("Số tham số", f"{eff['num_params_million']:.2f}M" if "num_params_million" in eff else "—")
                e4.metric("Best / Tổng epoch", f"{eff.get('best_epoch', '—')} / {eff.get('epochs_run', '—')}")

            hm_col, pc_col = st.columns([1.2, 1])
            with hm_col:
                st.markdown("**Confusion Matrix (Heatmap)**")
                st.altair_chart(confusion_heatmap(data), width="stretch")
            with pc_col:
                st.markdown("**Chỉ số theo từng lớp**")
                if "per_class" in data:
                    st.dataframe(
                        pd.DataFrame([
                            {
                                "Lớp": c["label"],
                                "Precision": f"{c['precision']:.2%}",
                                "Recall": f"{c['recall']:.2%}",
                                "F1-Score": f"{c['f1']:.2%}",
                                "Số ảnh": c["support"],
                            }
                            for c in data["per_class"]
                        ]),
                        hide_index=True,
                        width="stretch",
                    )

            if mode == REAL:
                hist_df = load_history(eval_key)
                if hist_df is not None and not hist_df.empty:
                    st.markdown("**Quá trình huấn luyện theo Epoch (Learning Curves)**")
                    unfreeze_df = pd.DataFrame([{"epoch": 3.5, "Ghi chú": "Mở khóa backbone (Epoch 4)"}])
                    rule = alt.Chart(unfreeze_df).mark_rule(
                        color="#d97706", strokeDash=[5, 4], strokeWidth=1.8
                    ).encode(x="epoch:Q", tooltip=["Ghi chú"])
                    hc1, hc2 = st.columns(2)
                    with hc1:
                        loss_m = hist_df.melt(id_vars=["epoch"], value_vars=["train_loss", "val_loss"],
                                              var_name="Tập", value_name="Loss")
                        loss_chart = alt.Chart(loss_m).mark_line(point=True).encode(
                            x=alt.X("epoch:Q", title="Epoch"),
                            y=alt.Y("Loss:Q", title="Cross-Entropy Loss"),
                            color=alt.Color("Tập:N", scale=alt.Scale(range=["#102e42", "#087f83"])),
                            tooltip=["epoch", "Tập", alt.Tooltip("Loss:Q", format=".4f")],
                        )
                        st.altair_chart(
                            (loss_chart + rule).properties(height=270, title="Train vs Validation Loss (vạch đứt: mở khóa backbone)"),
                            width="stretch",
                        )
                    with hc2:
                        f1_m = hist_df.melt(id_vars=["epoch"], value_vars=["train_macro_f1", "val_macro_f1"],
                                            var_name="Tập", value_name="Macro F1")
                        f1_chart = alt.Chart(f1_m).mark_line(point=True).encode(
                            x=alt.X("epoch:Q", title="Epoch"),
                            y=alt.Y("Macro F1:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                            color=alt.Color("Tập:N", scale=alt.Scale(range=["#102e42", "#087f83"])),
                            tooltip=["epoch", "Tập", alt.Tooltip("Macro F1:Q", format=".2%")],
                        )
                        st.altair_chart(
                            (f1_chart + rule).properties(height=270, title="Train vs Validation Macro F1 (vạch đứt: mở khóa backbone)"),
                            width="stretch",
                        )

with tab_data:
    st.subheader("Tập dữ liệu BRISC 2025, chống Data Leakage & Quy trình")
    ds = bench_data["dataset"]
    leak = ds["leakage_ablation"]
    st.markdown(
        "**Quy trình:** EDA → Kiểm tra ảnh lỗi (**0**) & lọc **170 ảnh trùng** (50 MD5 + 120 pHash) → "
        "Chia Stratified Train / Validation / Test (`seed = 42`) → Resize 224×224 → Chuẩn hóa ImageNet → "
        "Data Augmentation chỉ trên Train → Cross-Entropy Loss + Class Weight → Huấn luyện & đánh giá công bằng 3 mô hình."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ảnh gốc", f"{ds['raw_total']:,}".replace(",", "."), "BRISC 2025")
    m2.metric("Trùng / Lỗi", f"{ds['duplicates_removed']} / {ds['error_images']}", "50 MD5 · 120 pHash")
    m3.metric("Ảnh sạch", f"{ds['clean_total']:,}".replace(",", "."), "97,2% giữ lại")
    m4.metric("Tập Test sạch", f"{ds['splits']['test']}", "Train 4.118 · Val 727")

    st.warning(
        f"**Phát hiện & xử lý Data Leakage ({ds['leakage_train_test_pairs']} cặp trùng xuyên Train–Test):** "
        f"Thí nghiệm đối chứng trên **{leak['model']}** cho thấy trước khi lọc trùng, Accuracy đạt ảo "
        f"**{leak['before_dedup_acc']:.2%}** (Macro F1 {leak['before_dedup_f1']:.2%}); sau khi loại bỏ triệt để "
        f"rò rỉ dữ liệu, kết quả thực chất là **{leak['after_dedup_acc']:.2%}** (Macro F1 {leak['after_dedup_f1']:.2%}) "
        f"— loại bỏ **+{leak['inflation_pp']:.2f} điểm %** sai lệch lạc quan."
    )

    d1, d2 = st.columns([1.1, 1.15])
    split_dir = REPORTS / "data_split"
    dist_img = split_dir / "class_distribution.png"
    with d1:
        if dist_img.is_file():
            st.image(str(dist_img), caption="Phân bố 4 lớp trên tập BRISC 2025", width="stretch")
    with d2:
        st.markdown("**Bảng phân chia 5.830 ảnh sạch & trọng số lớp (Class Weights)**")
        st.dataframe(
            pd.DataFrame([
                {
                    "Lớp": c["label"],
                    "Tiếng Việt": LABEL_META.get(c["label"], {}).get("vi", ""),
                    "Gốc": c["raw"],
                    "Trùng lọc": c["dup"],
                    "Train": c["train"],
                    "Val": c["val"],
                    "Test": c["test"],
                    "Class Weight": f"{c['weight']:.4f}",
                }
                for c in ds["classes"]
            ]),
            hide_index=True,
            width="stretch",
        )
        st.markdown(
            "- **Thứ tự nhãn thống nhất:** `0: Glioma`, `1: Meningioma`, `2: No Tumor`, `3: Pituitary Tumor`\n"
            "- **Augmentation (chỉ tập Train):** RandomResizedCrop (80–100%), lật ngang, xoay ±15°, dịch 5%, sáng/tương phản ±20%\n"
            "- **Tối ưu hóa:** Adam (ResNet50, EfficientNetB0) & AdamW (Swin-Tiny) · 3 epoch đầu đóng băng backbone, từ epoch 4 fine-tune toàn mạng."
        )

    st.divider()
    st.subheader("Nhóm thực hiện (Đại học Nông Lâm TP.HCM · Data Mining)")
    st.dataframe(TEAM_MEMBERS, hide_index=True, width="stretch")
