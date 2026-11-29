# NeuroScan MRI — Phân loại khối u não từ ảnh MRI

Hệ thống nghiên cứu và ứng dụng minh họa phân loại ảnh MRI não T1 thành 4 lớp (**Glioma**, **Meningioma**, **Pituitary Tumor**, **No Tumor**) trên tập dữ liệu **BRISC 2025**, so sánh 3 kiến trúc **Swin Transformer**, **EfficientNetB0** và **ResNet50** trên cùng một quy trình tiền xử lý và đánh giá.

> [!NOTE]
> Dự án chỉ phục vụ mục đích học tập và nghiên cứu học thuật, **không** sử dụng cho chẩn đoán hoặc điều trị y khoa. Ứng dụng chạy hoàn toàn cục bộ (`localhost`) và không lưu ảnh tải lên xuống đĩa.

---

## Mục lục

- [Tập dữ liệu & Quy trình](#tập-dữ-liệu--quy-trình)
- [Kết quả thực nghiệm](#kết-quả-thực-nghiệm)
- [Tính năng ứng dụng](#tính-năng-ứng-dụng)
- [Cấu trúc dự án](#cấu-trúc-dự-án)
- [Cài đặt & Khởi chạy](#cài-đặt--khởi-chạy)
- [Huấn luyện mô hình](#huấn-luyện-mô-hình)
- [Kiểm thử & Xác minh](#kiểm-thử--xác-minh)

---

## Tập dữ liệu & Quy trình

- **Nguồn dữ liệu:** [BRISC 2025 — Annotated Dataset for Brain Tumor Segmentation and Classification](https://www.kaggle.com/datasets/briscdataset/brisc2025) (6.000 ảnh MRI gốc).
- **Làm sạch & chia tập:** Kiểm tra ảnh lỗi (**0 ảnh lỗi**) và loại trùng lặp (**170 ảnh trùng**), còn **5.830 ảnh sạch**, chia Stratified với `seed = 42`:
  - **Train:** `4.118` ảnh
  - **Validation:** `727` ảnh
  - **Test:** `985` ảnh (`253` Glioma · `294` Meningioma · `138` No Tumor · `300` Pituitary Tumor)
- **Quy trình huấn luyện thống nhất:**
  `EDA & Làm sạch` → `Stratified Split (seed=42)` → `RGB & Resize 224×224` → `Chuẩn hóa ImageNet` → `Data Augmentation (chỉ trên Train)` → `Cross-Entropy Loss + Class Weight` → `Early Stopping (Val Macro F1)` → `Đánh giá 1 lần trên Test`
- **Thứ tự nhãn thống nhất:** `0: Glioma`, `1: Meningioma`, `2: No Tumor`, `3: Pituitary Tumor`.

Chi tiết thống kê dữ liệu và phân bố lớp xem tại [reports/README.md](reports/README.md).

---

## Kết quả thực nghiệm

### 1. Transfer Learning (Pretrained ImageNet — bộ mô hình chính)

Cả 3 mô hình đều sử dụng trọng số pretrained ImageNet (đóng băng backbone 3 epoch đầu, sau đó fine-tune toàn mạng) và đánh giá trên **đúng cùng 985 ảnh Test** trong `reports/data_split/split.csv`:

| Mô hình | Kiến trúc | Best / Tổng epoch | Accuracy | Precision Macro | Recall Macro | Macro F1 | Tham số | Thời gian train | Dự đoán (T4, batch=1) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Swin Transformer** | `swin_tiny` (`timm`) | 13 / 18 | **97,56%** | **96,70%** | **97,94%** | **97,24%** | 27,52M | 12,2 phút | 13,03 ms |
| **EfficientNetB0** | `efficientnet_b0` | 20 / 25 | 97,06% | 96,16% | 97,51% | 96,72% | **4,01M** | 14,4 phút | 8,22 ms |
| **ResNet50** | `resnet50` | 9 / 14 | 95,43% | 93,98% | 96,07% | 94,65% | 23,52M | **7,0 phút** | **6,68 ms** |

### 2. Đối chiếu Transfer Learning vs. Train From Scratch

| Mô hình | Pretrained Accuracy / Macro F1 | From Scratch Accuracy / Macro F1 | Chênh lệch Accuracy |
| --- | :---: | :---: | :---: |
| **Swin Transformer** | **97,56%** / **97,24%** | 70,46% / 71,20% | **+27,10%** |
| **EfficientNetB0** | **97,06%** / **96,72%** | 95,23% / 94,59% | +1,83% |
| **ResNet50** | **95,43%** / **94,65%** | 90,05% / 89,44% | +5,38% |

> **Nhận xét chính:**
> - **Swin Transformer** đạt hiệu suất phân loại cao nhất (**97,56% Accuracy / 97,24% Macro F1**) khi áp dụng Transfer Learning, đồng thời thể hiện sự phụ thuộc lớn nhất vào trọng số pretrained trên tập dữ liệu y khoa quy mô vừa.
> - **EfficientNetB0** cân bằng tốt nhất giữa độ chính xác (**97,06%**) và kích thước mô hình (**4,01M tham số**, nhẹ hơn ~6,9 lần so với Swin-Tiny).
> - **ResNet50** hội tụ nhanh nhất (**7,0 phút**) và có độ trễ suy luận thấp nhất (**6,68 ms/ảnh** trên Tesla T4).

---

## Tính năng ứng dụng

Dự án cung cấp hai giao diện chạy trên cùng lõi suy luận PyTorch/ONNX ([app.py](app.py), [torch_backend.py](torch_backend.py)):

1. **Ứng dụng Streamlit** (`streamlit_app.py`) — gồm 4 tab trực quan:
   - **Phân tích & Dự đoán:** tải ảnh MRI (JPG/PNG tối đa 10 MB), xem ảnh gốc và ảnh sau tiền xử lý 224×224, hiển thị lớp dự đoán, độ tin cậy (%), thời gian dự đoán (ms), **Top-3** xác suất và xuất kết quả JSON.
   - **So sánh 3 mô hình:** chạy đồng thời ResNet50, EfficientNetB0 và Swin Transformer trên cùng một ảnh kèm bảng đối chiếu và biểu đồ cột xác suất 4 lớp.
   - **Đánh giá & Hiệu quả tính toán:** bảng & biểu đồ so sánh Accuracy, Precision/Recall/F1 Macro, thời gian train, tốc độ dự đoán, số tham số; **Heatmap Confusion Matrix** (số lượng + % theo hàng); chỉ số từng lớp và **Learning Curves** theo epoch.
   - **Dữ liệu & Quy trình:** thống kê làm sạch BRISC 2025 và biểu đồ phân bố 4 lớp.
2. **NeuroScan Web Studio + FastAPI** (`server.py`, `web/`) — giao diện web độc lập kèm REST API (Swagger UI tại `/docs`):

| Endpoint | Phương thức | Mô tả |
| --- | :---: | --- |
| `/api/models` | `GET` | Danh sách mô hình và trạng thái sẵn sàng trong `models/` |
| `/api/predict/{model_id}` | `POST` | Suy luận 1 ảnh JPG/PNG, trả về xác suất 4 lớp và `inference_ms` |
| `/api/compare` | `POST` | Chạy đối chiếu tối đa 3 mô hình trên cùng một ảnh |
| `/api/metrics` | `GET` | Tổng hợp chỉ số Test và hiệu quả tính toán của các mô hình |
| `/api/metrics/{model_id}` | `GET` | Chi tiết Confusion Matrix, chỉ số từng lớp và thông số hiệu năng |
| `/api/preview/{model_id}` | `POST` | Trả về ảnh PNG sau bước resize tiền xử lý của mô hình |

---

## Cấu trúc dự án

```text
neuroscan-mri/
├── streamlit_app.py           # Ứng dụng Streamlit (4 tab: Dự đoán, So sánh, Đánh giá, Dữ liệu)
├── server.py                  # Dịch vụ FastAPI phục vụ NeuroScan Web Studio & REST API
├── app.py                     # Lõi cấu hình, tiền xử lý, suy luận ONNX/PyTorch và tính chỉ số
├── torch_backend.py           # Bộ nạp checkpoint PyTorch (torchvision & timm swin_tiny)
├── web/                       # Giao diện NeuroScan Web Studio (HTML/CSS/JS)
├── models/                    # Cấu hình & metrics của 3 mô hình (trọng số .pth cài cục bộ)
│   ├── resnet50/              # model_config.json, metrics.json, [model.pth]
│   ├── efficientnet_b0/       # model_config.json, metrics.json, [model.pth]
│   └── swin/                  # model_config.json, metrics.json, [model.pth]
├── training/mri_pipeline/     # Mã nguồn tiền xử lý và khung huấn luyện chung
├── reports/                   # Kết quả đánh giá (pretrained/, from_scratch/, data_split/)
├── notebooks/                 # Notebook Colab huấn luyện (đã làm sạch output)
├── scripts/                   # Công cụ đối chiếu parity kỹ thuật (verify_pipeline.py)
├── verification/              # Báo cáo đối chiếu pipeline trên fixture & ảnh Test thật
├── tests/                     # Bộ kiểm thử tự động API (ONNX & PyTorch/timm)
├── Mo_Streamlit.command       # Trình khởi chạy nhanh Streamlit trên macOS (cổng 8501)
├── Mo_NeuroScan.command       # Trình khởi chạy nhanh FastAPI Web trên macOS (cổng 8002)
├── Mo_Streamlit_Windows.bat   # Trình khởi chạy nhanh Streamlit trên Windows (cổng 8501)
└── Mo_NeuroScan_Windows.bat   # Trình khởi chạy nhanh FastAPI Web trên Windows (cổng 8002)
```

---

## Cài đặt & Khởi chạy

### 1. Tạo môi trường & cài thư viện (Python 3.12)

#### macOS / Linux

```sh
git clone https://github.com/nhanQuachHong/neuroscan-mri.git
cd neuroscan-mri
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements-web.txt -r requirements-streamlit.txt -r requirements-pytorch.txt
```

#### Windows (PowerShell)

Yêu cầu cài sẵn **Python 3.12** từ [python.org](https://www.python.org/downloads/) (nhớ tích **Add python.exe to PATH** khi cài).

```powershell
git clone https://github.com/nhanQuachHong/neuroscan-mri.git
cd neuroscan-mri
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements-web.txt -r requirements-streamlit.txt -r requirements-pytorch.txt
```

> Nếu PowerShell báo lỗi chặn chạy script (`running scripts is disabled`), chạy một lần lệnh:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` rồi kích hoạt lại môi trường. Hoặc dùng **Command Prompt (`cmd`)** với lệnh `.venv312\Scripts\activate.bat`.

### 2. Cài đặt trọng số mô hình (`.pth`)

Các file trọng số `.pth` và ảnh MRI không được lưu trong Git (đã cấu hình trong `.gitignore`). Đặt các checkpoint đã huấn luyện vào đúng vị trí:

```text
models/resnet50/model.pth          # từ resnet50_best.pth
models/efficientnet_b0/model.pth   # từ efficientnet_b0_best.pth
models/swin/model.pth              # từ swin_tiny_best.pth
```

- Kiểm tra nhanh tính hợp lệ và chạy thử cả 3 mô hình:
  ```sh
  python app.py --verify-models
  ```
- Nếu chưa có trọng số `.pth`, cả hai ứng dụng vẫn mở được ở chế độ **Minh họa (dummy)** để xem giao diện mà không báo lỗi.
- Lõi suy luận cũng hỗ trợ mô hình định dạng **ONNX** (`model.onnx` + `model_config.json` theo mẫu trong `model_templates/`).

### 3. Chạy ứng dụng

- **Bản Streamlit (cổng `8501` — http://127.0.0.1:8501):**
  - Chạy trực tiếp (macOS / Linux / Windows đã kích hoạt `.venv312`):
    ```sh
    python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
    ```
  - Mở nhanh 1 lần chạy (tự tạo `.venv312`, tự cài thư viện và tự nhận các file `*_best.pth` đặt ở thư mục gốc):
    - **macOS:** `bash Mo_Streamlit.command`
    - **Windows:** nhấp đúp **`Mo_Streamlit_Windows.bat`** (hoặc chạy `.\Mo_Streamlit_Windows.bat` trong PowerShell/CMD)

- **Bản FastAPI Web Studio (cổng `8002` — http://127.0.0.1:8002):**
  - Chạy trực tiếp (macOS / Linux / Windows đã kích hoạt `.venv312`):
    ```sh
    python -m uvicorn server:api --host 127.0.0.1 --port 8002
    ```
  - Mở nhanh 1 lần chạy:
    - **macOS:** `bash Mo_NeuroScan.command`
    - **Windows:** nhấp đúp **`Mo_NeuroScan_Windows.bat`** (hoặc chạy `.\Mo_NeuroScan_Windows.bat` trong PowerShell/CMD)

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

1. **Bộ unit test API (ONNX, PyTorch, `timm` Swin-Tiny, `/api/compare`, metrics):**
   ```sh
   python -m pip install -r requirements-test.txt
   python -m unittest discover -s tests -v
   ```
2. **Đối chiếu parity giữa ứng dụng và mã huấn luyện gốc:**
   ```sh
   python scripts/verify_pipeline.py --model all --report verification/all_models_pipeline.json
   ```
   - **Fixture kỹ thuật** ([verification/all_models_pipeline.json](verification/all_models_pipeline.json)): cả 3 checkpoint đạt parity trên 4 định dạng đầu vào (`rgb_png`, `grayscale_png`, `rgb_jpeg`, `exif_rotated_jpeg`) với sai lệch xác suất tối đa `< 1e-7`.
   - **Ảnh MRI Test thật** ([verification/real_mri_samples_parity.json](verification/real_mri_samples_parity.json)): đối chiếu 8 ảnh trích từ tập Test BRISC 2025 (đủ 4 lớp) qua cả 3 mô hình (**24/24 dự đoán Top-1 khớp 100%** với file dự đoán xuất từ GPU Colab T4).
