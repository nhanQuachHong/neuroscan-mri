# NeuroScan MRI — Phân loại khối u não từ ảnh MRI kèm Grad-CAM XAI

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-torchvision%20%2B%20timm-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Web%20Studio-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Clinical%20UI-FF4B4B?logo=streamlit&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-BRISC%202025%20(5.830%20clean)-087f83)
![Best Accuracy](https://img.shields.io/badge/Best%20Test%20Acc-97.56%25%20(Swin--Tiny)-0f8a5f)
![Unit Tests](https://img.shields.io/badge/Unit%20Tests-9%2F9%20Passing-16a34a)

Hệ thống nghiên cứu và ứng dụng suy luận cục bộ phân loại ảnh MRI não chuỗi xung T1 thành 4 lớp (**Glioma**, **Meningioma**, **Pituitary Tumor**, **No Tumor**) trên tập dữ liệu **BRISC 2025**, so sánh công bằng 3 kiến trúc **Swin Transformer**, **EfficientNetB0** và **ResNet50** trên cùng quy trình làm sạch rò rỉ dữ liệu, tiền xử lý, đánh giá và giải thích trực quan **Grad-CAM**.

> [!NOTE]
> Dự án chỉ phục vụ mục đích học tập và nghiên cứu học thuật, **không** sử dụng cho chẩn đoán hoặc điều trị y khoa. Ứng dụng chạy hoàn toàn cục bộ (`localhost`) và không lưu ảnh người dùng tải lên xuống đĩa.

---

## Mục lục

- [Giao diện ứng dụng](#giao-diện-ứng-dụng)
- [Kiến trúc hệ thống](#kiến-trúc-hệ-thống)
- [Tập dữ liệu BRISC 2025 & Chống Data Leakage](#tập-dữ-liệu-brisc-2025--chống-data-leakage)
- [Kết quả thực nghiệm](#kết-quả-thực-nghiệm)
- [Giải thích AI (Grad-CAM) & Ca biên khó](#giải-thích-ai-grad-cam--ca-biên-khó)
- [Tính năng ứng dụng & REST API](#tính-năng-ứng-dụng--rest-api)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Cài đặt & Khởi chạy](#cài-đặt--khởi-chạy)
- [Huấn luyện mô hình](#huấn-luyện-mô-hình)
- [Kiểm thử & Xác minh](#kiểm-thử--xác-minh)

---

## Giao diện ứng dụng

| Web Studio (`:8002`) — Dự đoán & Grad-CAM Heatmap | Web Studio (`:8002`) — So sánh đồng thời 3/3 mô hình |
| :---: | :---: |
| ![NeuroScan Web Studio Grad-CAM](docs/screenshots/web_studio_gradcam.png) | ![NeuroScan Web Studio Compare](docs/screenshots/web_studio_compare.png) |
| *Swin Transformer dự đoán đúng ca khó `Meningioma (00487)` đạt 100%, lớp nhiệt Grad-CAM phủ trúng khối u đỉnh sọ kèm thanh chỉnh độ mờ và nhật ký phiên.* | *Đối chiếu ResNet50, EfficientNetB0 và Swin Transformer trên cùng ảnh kèm cảnh báo bất đồng và biểu đồ cột xác suất 4 lớp.* |

<p align="center">
  <img src="docs/screenshots/streamlit_gradcam.png" alt="NeuroScan Streamlit Clinical Light Theme & Grad-CAM" width="94%">
  <br>
  <em>Ứng dụng Streamlit (<code>:8501</code>) với giao diện sáng y khoa, hiển thị song song ảnh gốc &amp; 224×224, nhãn tiếng Việt, thanh trượt độ mờ Grad-CAM và tải PNG/JSON.</em>
</p>

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    D["BRISC 2025 (6.000 ảnh gốc)"] --> C["EDA & Làm sạch (MD5 + pHash)"]
    C --> S["5.830 ảnh sạch (Stratified seed=42)"]
    S --> T["Huấn luyện 2 giai đoạn (Weighted CE + AMP)"]
    T --> M["3 Checkpoint .pth (ResNet50 · EfficientNetB0 · Swin-Tiny)"]
    M --> CORE["Lõi suy luận & Grad-CAM (src/app.py · src/torch_backend.py)"]
    CORE --> WEB["FastAPI Web Studio (:8002)"]
    CORE --> ST["Streamlit App (:8501)"]
```

---

## Tập dữ liệu BRISC 2025 & Chống Data Leakage

- **Nguồn dữ liệu:** [BRISC 2025 — Annotated Dataset for Brain Tumor Segmentation and Classification](https://www.kaggle.com/datasets/briscdataset/brisc2025) (`6.000` ảnh MRI T1 gốc, `0` ảnh lỗi).
- **Làm sạch trùng lặp:** Phát hiện và loại bỏ **170 ảnh trùng** (**50** trùng tuyệt đối theo `MD5` và **120** trùng cảm quan theo `pHash` khoảng cách `0`), còn **5.830 ảnh sạch**, chia phân tầng (*Stratified Split*, `seed = 42`).

> [!IMPORTANT]
> **Bằng chứng chống rò rỉ dữ liệu (Data Leakage):** Trong 170 ảnh trùng phát hiện được có **105 cặp trùng xuyên tập Train–Test**. Thực nghiệm đối chứng trên **ResNet50** chứng minh nếu không lọc trùng, độ chính xác bị thổi phồng giả lên **98,70% Accuracy / 98,83% Macro F1**; sau khi loại bỏ triệt để rò rỉ, kết quả thực chất là **95,43% Accuracy / 94,65% Macro F1** (**loại bỏ +3,27 điểm % sai lệch lạc quan**).

### Phân bố 5.830 ảnh sạch & trọng số lớp (Class Weights)

| Thứ tự | Lớp | Tên tiếng Việt | Ảnh gốc | Trùng đã lọc | Train | Val | Test | Class Weight |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | **Glioma** | U thần kinh đệm | 1.401 | 4 | 972 | 172 | 253 | `1.0592` |
| `1` | **Meningioma** | U màng não | 1.635 | 129 | 1.030 | 182 | 294 | `0.9995` |
| `2` | **No Tumor** | Không phát hiện khối u | 1.207 | 13 | 898 | 158 | 138 | `1.1464` |
| `3` | **Pituitary Tumor** | U tuyến yên | 1.757 | 24 | 1.218 | 215 | 300 | `0.8452` |
| — | **Tổng cộng** | — | **6.000** | **170** | **4.118** | **727** | **985** | — |

<p align="center">
  <img src="reports/data_split/class_distribution.png" alt="Phân bố 4 lớp tập dữ liệu BRISC 2025" width="72%">
</p>

- **Quy trình huấn luyện thống nhất:** `EDA & Làm sạch` → `Stratified Split (seed=42)` → `RGB & Resize 224×224` → `Chuẩn hóa ImageNet` → `Data Augmentation (chỉ trên Train, không lật dọc)` → `Cross-Entropy Loss + Class Weight` → `Đóng băng backbone 3 epoch đầu, mở băng từ Epoch 4` → `Early Stopping (Val Macro F1)` → `Đánh giá 1 lần trên Test`.

Chi tiết thống kê dữ liệu và danh sách ảnh trùng xem tại [reports/README.md](reports/README.md).

---

## Kết quả thực nghiệm

### 1. Transfer Learning (Pretrained ImageNet — bộ mô hình chính)

Cả 3 mô hình đều sử dụng trọng số pretrained ImageNet (tối đa 30 epoch, đóng băng backbone 3 epoch đầu rồi fine-tune toàn mạng) và đánh giá trên **đúng cùng 985 ảnh Test sạch** trong `reports/data_split/split.csv`:

| Mô hình | Kiến trúc | Best / Tổng epoch | Accuracy | Precision Macro | Recall Macro | Macro F1 | Tham số | Thời gian train | Dự đoán (T4, batch=1) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin Transformer** | `swin_tiny` (`timm`) | 13 / 18 | **97,56%** | **96,70%** | **97,94%** | **97,24%** | 27,52M | 12,2 phút | 13,03 ms |
| **EfficientNetB0** | `efficientnet_b0` | 20 / 25 | 97,06% | 96,16% | 97,51% | 96,72% | **4,01M** | 14,4 phút | 8,22 ms |
| **ResNet50** | `resnet50` | 9 / 14 | 95,43% | 93,98% | 96,07% | 94,65% | 23,52M | **7,0 phút** | **6,68 ms** |

### 2. Đối chiếu Transfer Learning vs. Train From Scratch (tối đa 60 epoch)

| Mô hình | Pretrained Accuracy / Macro F1 | From Scratch Accuracy / Macro F1 | Chênh lệch Accuracy |
| --- | :---: | :---: | :---: |
| **Swin Transformer** | **97,56%** / **97,24%** | 70,46% / 71,20% | **+27,10 điểm %** |
| **EfficientNetB0** | **97,06%** / **96,72%** | 95,23% / 94,59% | +1,83 điểm % |
| **ResNet50** | **95,43%** / 94,65% | 95,13% / **94,96%** (60 ep, 35,8 phút) | +0,30 điểm % (nhanh gấp 5,1×) |

> **Nhận xét chính:**
> - **Swin Transformer** đạt hiệu suất phân loại cao nhất (**97,56% Accuracy / 97,24% Macro F1**) khi áp dụng Transfer Learning, đồng thời thể hiện sự phụ thuộc lớn nhất vào trọng số pretrained trên tập dữ liệu y khoa quy mô vừa.
> - **EfficientNetB0** cân bằng tốt nhất giữa độ chính xác (**97,06%**) và kích thước mô hình (**4,01M tham số**, nhẹ hơn ~6,9 lần so với Swin-Tiny).
> - **ResNet50** hội tụ nhanh nhất (**7,0 phút**) và có độ trễ suy luận thấp nhất (**6,68 ms/ảnh** trên Tesla T4).

---

## Giải thích AI (Grad-CAM) & Ca biên khó

Cả hai giao diện đều tích hợp **Grad-CAM thời gian thực** ([src/torch_backend.py](src/torch_backend.py)) sử dụng forward/backward hook an toàn luồng (thread-safe), bản đồ màu Turbo và thanh trượt điều chỉnh độ mờ (`0–100%`):

| Kiến trúc | Lớp mục tiêu Grad-CAM | Hình dạng Feature Map | Ghi chú xử lý |
| :--- | :--- | :---: | :--- |
| **ResNet50** | `layer4[-1]` | `(1, 2048, 7, 7)` (NCHW) | Nội suy song tuyến về `224×224` |
| **EfficientNetB0** | `features[-1]` | `(1, 1280, 7, 7)` (NCHW) | Nội suy song tuyến về `224×224` |
| **Swin Transformer** | `norm` (`swin_tiny`) | `(1, 7, 7, 768)` (NHWC) | Tự động hoán vị `NHWC → NCHW` trước khi tính trọng số kênh |

### Đối chiếu trên ca biên khó `test_00487_me_sa_t1` (Nhãn thực: `Meningioma`, Sagittal T1)

| Mô hình | Dự đoán Top-1 | Độ tin cậy | Top-2 | Đánh giá |
| :--- | :--- | :---: | :--- | :---: |
| **Swin Transformer** | **Meningioma** (U màng não) | **100,00%** | No Tumor (0,0%) | Đúng · Grad-CAM tập trung chính xác vào khối u đỉnh sọ |
| **EfficientNetB0** | **Meningioma** (U màng não) | **92,55%** | No Tumor (6,6%) | Đúng · Grad-CAM khoanh đúng vùng tổn thương |
| **ResNet50** | No Tumor (Không có u) | 86,64% | Meningioma (13,3%) | Nhầm lớp · Kích hoạt cảnh báo bất đồng trên tab So sánh |

---

## Tính năng ứng dụng & REST API

Dự án cung cấp hai giao diện chạy trực tiếp trên cùng lõi suy luận PyTorch/ONNX ([src/app.py](src/app.py), [src/torch_backend.py](src/torch_backend.py)):

1. **Ứng dụng Streamlit** (`streamlit_app.py`, giao diện sáng y khoa tại `.streamlit/config.toml`) — gồm 4 tab trực quan:
   - **Phân tích & Grad-CAM:** tải ảnh MRI (JPG/PNG tối đa 10 MB) hoặc chọn nhanh ảnh mẫu Test BRISC 2025, xem song song ảnh gốc & ảnh sau tiền xử lý 224×224, hiển thị nhãn tiếng Anh/tiếng Việt, mô tả lâm sàng, badge độ tin cậy, **Top-3** xác suất, **bản đồ giải thích Grad-CAM** có thanh chỉnh độ mờ (`0–100%`) và tải JSON / PNG lớp phủ.
   - **So sánh 3 mô hình:** chạy đồng thời ResNet50, EfficientNetB0 và Swin Transformer trên cùng ảnh kèm **cảnh báo đồng thuận / bất đồng**, bảng đối chiếu và biểu đồ cột xác suất 4 lớp.
   - **Đánh giá & Đối chứng:** bảng & biểu đồ so sánh Accuracy, Precision/Recall/F1 Macro, thời gian train, tốc độ dự đoán, số tham số; **đối chứng Pretrained vs. From Scratch (60 epoch)**; **Heatmap Confusion Matrix**; chỉ số từng lớp và **Learning Curves** có mốc mở khóa backbone (Epoch 3,5).
   - **Dữ liệu & Quy trình:** thống kê làm sạch BRISC 2025, đối chứng **Data Leakage (`98,70% → 95,43%`)**, bảng phân chia 5.830 ảnh sạch + Class Weight và biểu đồ phân bố 4 lớp.
2. **NeuroScan Web Studio + FastAPI** (`src/server.py`, `src/web/`) — giao diện web độc lập tách module (`index.html`, `styles.css`, `integration.js`) chạy suy luận trực tiếp trên mô hình thật, hỗ trợ **Grad-CAM thời gian thực**, nhật ký phiên tạm thời (in-memory), phiếu in/PDF và REST API (Swagger UI tại `/docs`):

| Endpoint | Phương thức | Mô tả |
| --- | :---: | --- |
| `/api/health` | `GET` | Kiểm tra trạng thái sống của dịch vụ API |
| `/api/models` | `GET` | Danh sách mô hình và trạng thái sẵn sàng trong `models/` |
| `/api/predict/{model_id}` | `POST` | Suy luận 1 ảnh JPG/PNG, trả về xác suất 4 lớp và `inference_ms` |
| `/api/explain/{model_id}` | `POST` | Tính **Grad-CAM** cho mô hình PyTorch (tùy chọn `?class_idx=0..3`), trả về PNG heatmap/overlay base64 |
| `/api/compare` | `POST` | Chạy đối chiếu tối đa 3 mô hình trên cùng một ảnh |
| `/api/metrics` | `GET` | Tổng hợp chỉ số Test và hiệu quả tính toán của các mô hình |
| `/api/metrics/{model_id}` | `GET` | Chi tiết Confusion Matrix, chỉ số từng lớp và thông số hiệu năng |
| `/api/benchmarks` | `GET` | Dữ liệu đối chứng Pretrained vs. From Scratch, Learning Curves và thống kê BRISC 2025 |
| `/api/samples` | `GET` | Danh sách ảnh MRI mẫu cục bộ trong `data/demo_samples/` (nếu có) |
| `/api/samples/{sample_id}` | `GET` | Tải nội dung 1 ảnh MRI mẫu cục bộ để demo nhanh |
| `/api/preview/{model_id}` | `POST` | Trả về ảnh PNG sau bước resize tiền xử lý của mô hình |

<details>
<summary><b>Ví dụ gọi nhanh REST API bằng <code>curl</code> (khi FastAPI chạy trên cổng 8002)</b></summary>

```sh
# 1. Kiểm tra danh sách mô hình sẵn sàng
curl -s http://127.0.0.1:8002/api/models

# 2. Dự đoán 1 ảnh MRI với Swin Transformer
curl -s -X POST http://127.0.0.1:8002/api/predict/swin \
  --data-binary @data/demo_samples/02_meningioma_ca_kho_test00487.jpg

# 3. So sánh đồng thời cả 3 mô hình
curl -s -X POST http://127.0.0.1:8002/api/compare \
  --data-binary @data/demo_samples/02_meningioma_ca_kho_test00487.jpg

# 4. Tạo bản đồ giải thích Grad-CAM (tùy chọn ?class_idx=1 cho Meningioma)
curl -s -X POST "http://127.0.0.1:8002/api/explain/swin?class_idx=1" \
  --data-binary @data/demo_samples/02_meningioma_ca_kho_test00487.jpg
```

</details>

---

## Cấu trúc dự án

```text
neuroscan-mri/
├── .streamlit/
│   └── config.toml            # Theme sáng đồng bộ y khoa cho Streamlit
├── docs/
│   ├── report_ieee/           # Báo cáo khoa học LaTeX chuẩn IEEE
│   └── screenshots/           # Ảnh chụp giao diện thực tế dùng cho README
├── launchers/                 # Trình khởi chạy nhanh macOS (.command) & Windows (.bat)
├── models/                    # Cấu hình, metrics & templates/ cho 3 mô hình (.pth cài cục bộ)
├── reports/                   # Kết quả đánh giá (pretrained/, from_scratch/, data_split/, verification/)
├── scripts/                   # Công cụ đối chiếu parity kỹ thuật (verify_pipeline.py)
├── src/
│   ├── app.py                 # Lõi tiền xử lý, suy luận, Grad-CAM, benchmarks & mẫu cục bộ
│   ├── server.py              # REST API FastAPI & phục vụ giao diện Web Studio
│   ├── torch_backend.py       # Nạp checkpoint PyTorch/timm & tính Grad-CAM thread-safe
│   └── web/                   # Frontend tách module (index.html, styles.css, integration.js)
├── tests/                     # Bộ kiểm thử tự động 9 test case (ONNX, PyTorch, timm, Grad-CAM)
├── training/                  # Mã nguồn huấn luyện (mri_pipeline/) & Colab notebook (notebooks/)
├── .gitignore
├── README.md
├── requirements.txt           # Toàn bộ thư viện cần thiết (Streamlit, FastAPI, PyTorch, timm, ONNX)
└── streamlit_app.py           # Điểm vào chính của ứng dụng Streamlit
```

---

## Cài đặt & Khởi chạy

### 1. Tạo môi trường & cài thư viện (Python 3.11 / 3.12)

#### macOS / Linux

```sh
git clone https://github.com/nhanQuachHong/neuroscan-mri.git
cd neuroscan-mri
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

#### Windows (PowerShell)

Yêu cầu cài sẵn **Python 3.11 hoặc 3.12** từ [python.org](https://www.python.org/downloads/) (tích **Add python.exe to PATH** khi cài).

```powershell
git clone https://github.com/nhanQuachHong/neuroscan-mri.git
cd neuroscan-mri
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> Nếu PowerShell báo lỗi chặn chạy script (`running scripts is disabled`), chạy một lần lệnh:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` rồi kích hoạt lại môi trường. Hoặc dùng **Command Prompt (`cmd`)** với lệnh `.venv312\Scripts\activate.bat`.

### 2. Cài đặt trọng số mô hình (`.pth`) & ảnh mẫu tùy chọn

Các file trọng số `.pth` và ảnh MRI không được lưu trong Git (đã cấu hình trong `.gitignore`). Đặt các checkpoint đã huấn luyện vào đúng vị trí:

```text
models/resnet50/model.pth          # từ resnet50_best.pth
models/efficientnet_b0/model.pth   # từ efficientnet_b0_best.pth
models/swin/model.pth              # từ swin_tiny_best.pth
```

- **Ảnh mẫu demo nhanh (tùy chọn):** Đặt các ảnh MRI JPG/PNG cục bộ vào `data/demo_samples/` để tự động bật thanh nút chọn nhanh ảnh mẫu trên cả Web Studio và Streamlit.
- **Kiểm tra nhanh tính hợp lệ và chạy thử cả 3 mô hình:**
  ```sh
  python -m src.app --verify-models
  ```
- Nếu thiếu file trọng số `.pth`, giao diện vẫn hiển thị đầy đủ kết quả đánh giá/đối chứng từ `reports/` và thông báo rõ mô hình nào chưa có checkpoint cục bộ.
- Lõi suy luận cũng hỗ trợ mô hình định dạng **ONNX** (`model.onnx` + `model_config.json` theo mẫu trong `models/templates/`).

### 3. Chạy ứng dụng

- **Bản Streamlit (cổng `8501` — http://127.0.0.1:8501):**
  - Chạy trực tiếp (macOS / Linux / Windows đã kích hoạt môi trường ảo):
    ```sh
    python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
    ```
  - Mở nhanh 1 lần chạy (tự tạo `.venv312`, tự cài thư viện và tự nhận các file `*_best.pth` đặt ở thư mục gốc):
    - **macOS:** `bash launchers/Mo_Streamlit.command`
    - **Windows:** nhấp đúp **`launchers/Mo_Streamlit_Windows.bat`** (hoặc chạy `.\launchers\Mo_Streamlit_Windows.bat`)

- **Bản FastAPI Web Studio (cổng `8002` — http://127.0.0.1:8002):**
  - Chạy trực tiếp:
    ```sh
    python -m uvicorn src.server:api --host 127.0.0.1 --port 8002
    ```
  - Mở nhanh 1 lần chạy:
    - **macOS:** `bash launchers/Mo_NeuroScan.command`
    - **Windows:** nhấp đúp **`launchers/Mo_NeuroScan_Windows.bat`** (hoặc chạy `.\launchers\Mo_NeuroScan_Windows.bat`)

> **Chọn thiết bị suy luận:** Mặc định PyTorch ưu tiên `cuda` → `mps` → `cpu`. Khi cần ép chạy CPU:
> - **macOS / Linux:** `NEUROSCAN_DEVICE=cpu python -m streamlit run streamlit_app.py`
> - **Windows PowerShell:** `$env:NEUROSCAN_DEVICE="cpu"; python -m streamlit run streamlit_app.py`
> - **Windows CMD:** `set NEUROSCAN_DEVICE=cpu && python -m streamlit run streamlit_app.py`

---

## Huấn luyện mô hình

Mã nguồn huấn luyện dùng chung nằm tại [training/mri_pipeline/](training/mri_pipeline/README.md). Với tập dữ liệu BRISC 2025 và file `reports/data_split/split.csv`:

```sh
cd training/mri_pipeline
python train.py --model resnet50        --split-csv ../../reports/data_split/split.csv --data-root /path/to/brisc2025 --out-dir outputs
python train.py --model efficientnet_b0 --split-csv ../../reports/data_split/split.csv --data-root /path/to/brisc2025 --out-dir outputs
python train.py --model swin_tiny       --split-csv ../../reports/data_split/split.csv --data-root /path/to/brisc2025 --out-dir outputs
```

Thêm `--no-pretrained --freeze-epochs 0` để tái lập thí nghiệm huấn luyện từ đầu (from scratch).

---

## Kiểm thử & Xác minh

1. **Bộ unit test tự động (`9/9` test case — ONNX, PyTorch, `timm` Swin-Tiny, Grad-CAM cả 3 kiến trúc, hậu kiểm parity sau Grad-CAM, `/api/compare`, `/api/benchmarks`, `/api/samples`, `/api/metrics`):**
   ```sh
   python -m unittest discover -s tests -v
   ```
2. **Đối chiếu parity giữa ứng dụng và mã huấn luyện gốc:**
   ```sh
   python scripts/verify_pipeline.py --model all --report reports/verification/all_models_pipeline.json
   ```
   - **Fixture kỹ thuật** ([reports/verification/all_models_pipeline.json](reports/verification/all_models_pipeline.json)): cả 3 checkpoint đạt parity trên 4 định dạng đầu vào (`rgb_png`, `grayscale_png`, `rgb_jpeg`, `exif_rotated_jpeg`) với sai lệch xác suất tối đa `< 1e-7`.
   - **Ảnh MRI Test thật** ([reports/verification/real_mri_samples_parity.json](reports/verification/real_mri_samples_parity.json)): đối chiếu 8 ảnh trích từ tập Test BRISC 2025 (đủ 4 lớp) qua cả 3 mô hình (**24/24 dự đoán Top-1 khớp 100%** với file dự đoán xuất từ GPU Colab T4).
