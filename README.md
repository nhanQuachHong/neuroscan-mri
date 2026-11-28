# NeuroScan MRI

Ứng dụng đồ án phân loại ảnh MRI não thành Glioma, Meningioma, Pituitary Tumor và No Tumor.
Giao diện được giữ từ bản mẫu NeuroScan: Phân tích ảnh, So sánh mô hình, Đánh giá mô hình và Thông tin dự án.

## Mở nhanh trên Mac

Trong Terminal tại thư mục dự án, chạy:

```sh
bash Mo_NeuroScan.command
```

Khi thấy `Uvicorn running`, mở http://127.0.0.1:8002 và giữ Terminal mở.
Script dùng Python 3.12, tự tạo `.venv312` và cài các thư viện còn thiếu khi có mạng.
Mặc định dùng CPU. Dừng ứng dụng bằng Ctrl+C.

Nếu chưa có checkpoint, giao diện vẫn mở ở chế độ minh họa và API thật báo thiếu mô hình.
Đặt `resnet50_best.pth`, `efficientnet_b0_best.pth` và/hoặc `swin_tiny_best.pth` của nhóm cạnh
`Mo_NeuroScan.command` rồi mở lại; script tự sao chép các checkpoint vào
`models/resnet50/model.pth`, `models/efficientnet_b0/model.pth` và `models/swin/model.pth`
nếu vị trí đích còn trống. Cũng có thể đặt trực tiếp file `model.pth` vào từng thư mục tương ứng.
Không ghi đè checkpoint hiện có. Khi có checkpoint nhưng kiểm tra nạp mô hình thất bại, script dừng
và hiển thị lỗi thay vì báo sẵn sàng giả.

Để dự đoán, chọn **Mô hình thật → ResNet50 / EfficientNetB0 / Swin Transformer**, tải ảnh JPG/PNG và chạy dự đoán hoặc sang mục **So sánh mô hình** để chạy đối chiếu cả 3 mô hình trên cùng một ảnh.
Thứ tự nhãn đã cấu hình thống nhất cho cả 3 mô hình là **Glioma → Meningioma → No Tumor → Pituitary Tumor**.
Các thông số RGB, bilinear 224 × 224 và chuẩn hóa ImageNet đã đối chiếu với mã gốc tại
`training/mri_pipeline/`. Cả 3 cấu hình dùng `exif_transpose: false` để giữ đúng hành vi
của dataset huấn luyện, kể cả ảnh có cờ hướng EXIF.

## Khôi phục Git cho bản giải nén

Bản giải nén không có `.git`, vì vậy `git fetch` hoặc `git pull` không hoạt động.
Chạy một lần trong Terminal thường trên Mac:

```sh
bash Khoi_phuc_Git.command
```

Script tạo metadata Git, nối với `nhanQuachHong/neuroscan-mri`, tải nhánh
`feat/mri-demo-application` và đặt nhánh theo dõi. Nó chỉ đặt HEAD và index, giữ nguyên
mọi file làm việc; các khác biệt cục bộ vẫn xuất hiện trong `git status`. Script dừng
nếu đã có `.git`. Nếu mất mạng giữa chừng sau khi tạo `.git`, chạy `git fetch origin`
và hoàn tất thiết lập nhánh bằng tay; không xóa `.git` để chạy lại nếu có lịch sử cần giữ.

## Nguồn huấn luyện, split dữ liệu và kết quả bàn giao

Xem [reports/README.md](reports/README.md) và [notebooks/README.md](notebooks/README.md).
Tập chia chính thức (`split.csv` gồm 4.118 train / 727 val / 985 test) và các bảng kiểm tra dữ liệu
được lưu tại `reports/data_split/`. Kết quả **Transfer Learning (Pretrained ImageNet)** chính thức
của cả 3 mô hình trên đúng cùng 985 ảnh test được lưu tại `reports/pretrained/` và ánh xạ vào
`models/<id>/metrics.json` (bản đối chiếu train từ đầu lưu tại `reports/from_scratch/`):

| Mô hình | Chế độ train | Thư mục | Accuracy | Precision Macro | Recall Macro | F1 Macro |
| --- | --- | --- | --- | --- | --- | --- |
| **Swin Transformer (`swin_tiny`)** | Pretrained ImageNet | `models/swin` | **97,56%** | **96,70%** | **97,94%** | **97,24%** |
| **EfficientNetB0** | Pretrained ImageNet | `models/efficientnet_b0` | 97,06% | 96,16% | 97,51% | 96,72% |
| **ResNet50** | Pretrained ImageNet | `models/resnet50` | 95,43% | 93,98% | 96,07% | 94,65% |

Mã gốc trong `mri_pipeline_phan2_Tri.zip` nằm tại `training/mri_pipeline/`. Các file trọng số
`models/*/model.pth` được cài cục bộ trên máy và không đưa vào Git. Kết quả lượt ResNet50 pretrained
trước đó (985 ảnh test, Accuracy 95,43%, Macro F1 94,65%) vẫn được giữ tại `notebooks/resnet50_metrics.original.json`.

Đối chiếu đồng thời cả 3 checkpoint đang cài với chính hàm dựng mô hình và phép tiền xử lý của mã gốc:

```sh
.venv312/bin/python scripts/verify_pipeline.py --model all --report verification/all_models_pipeline.json
```

Mặc định lệnh dùng bốn đầu vào tổng hợp (PNG RGB, PNG xám, JPEG và JPEG có hướng EXIF).
Báo cáo đối chiếu lưu ở `verification/all_models_pipeline.json` (và `verification/resnet50_pipeline.json`
cho lệnh cũ `scripts/verify_resnet50_pipeline.py`). Đây là đối chiếu kỹ thuật, không phải đánh giá lại accuracy MRI.
Để đối chiếu một ảnh test thật, thêm `--image /duong/dan/anh.jpg`; có thể lặp tùy chọn này.

Ngoài test ONNX bên dưới, kiểm tra riêng đường PyTorch bằng:

```sh
python -m pip install -r requirements-web.txt -r requirements-pytorch.txt
python -m unittest discover -s tests -p test_pytorch.py -v
```

Ba test PyTorch dùng trọng số ngẫu nhiên tạo tạm, kiểm tra checkpoint bọc trong
`model_state_dict` có tiền tố `module.`, đầu Dropout → Linear, tiền xử lý so với torchvision,
xác suất trả về qua API, ảnh lỗi và checkpoint bị thiếu. Test không xác nhận trọng số
được huấn luyện của nhóm hay độ chính xác MRI.

## Chạy bản chính: giao diện NeuroScan + FastAPI

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-web.txt
python -m uvicorn server:api --host 127.0.0.1 --port 8000
```

Mở http://127.0.0.1:8000. Chọn **Dùng hình mô phỏng → Chạy minh họa kết quả**.
Ba mô hình minh họa là ResNet50, EfficientNetB0 và Swin Transformer; các điểm dự đoán minh họa là giả lập. Swagger ở http://127.0.0.1:8000/docs.
Các API chính: POST /api/predict/{model_id}, POST /api/compare, GET /api/metrics/{model_id}.
Hai API POST nhận bytes của ảnh JPG/PNG, tối đa 10 MB.

## Bàn giao checkpoint PyTorch (.pth)

1. Cài thêm `python -m pip install -r requirements-pytorch.txt`.
2. Tạo từng thư mục riêng, ví dụ `models/resnet50/`, đặt checkpoint tên `model.pth`.
3. Sao chép `model_templates/model_config.pytorch.example.json` thành `model_config.json`
   cạnh checkpoint. Chọn `architecture`: `resnet50`, `efficientnet_b0`, `swin_tiny` (`timm`
   `swin_tiny_patch4_window7_224` theo `training/mri_pipeline/models.py`), hoặc biến thể Swin của torchvision
   (`swin_t`, `swin_s`, `swin_b`, `swin_v2_t`, `swin_v2_s`, `swin_v2_b`).
   Điền đúng kích thước, resize, chuẩn hóa và thứ tự nhãn theo notebook.
4. Chạy `python app.py --verify-models` (hoặc `--verify-ready` nếu mới đặt một phần checkpoint). Tải lại trang và chọn **Mô hình thật**.
   Dùng cùng ảnh kiểm tra để đối chiếu đầu ra với notebook.
5. Thêm `metrics.json` nếu nhóm đã đánh giá trên tập test. Xem cấu trúc bên dưới.

Backend dựng lại **kiến trúc torchvision chuẩn và `swin_tiny` từ `timm` với đầu phân loại 4 lớp**. Checkpoint có thể
là state_dict trực tiếp hoặc nằm trong trường state_dict/model_state_dict.
Nếu nhóm dùng kiến trúc tùy biến hoặc đầu phân loại khác, hãy xuất ONNX
hoặc điều chỉnh bộ dựng mô hình tương ứng; chỉ đổi đuôi file sẽ không chạy được.
Bản web so sánh tối đa ba gói mô hình trong models/.

## Chạy bản Streamlit theo yêu cầu đồ án

Trên Mac có thể mở nhanh bằng:

```sh
bash Mo_Streamlit.command
```

Hoặc chạy thủ công:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-streamlit.txt -r requirements-pytorch.txt
python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

Mở địa chỉ Streamlit in trong Terminal (thường là http://127.0.0.1:8501).
Nếu đã cài sẵn checkpoint trong `models/`, app mặc định bật **Mô hình thật**; ngược lại mở ở chế độ
**Minh họa (dummy)** với 3 mô hình ResNet50, EfficientNetB0 và Swin Transformer.
Bản Streamlit gồm 4 tab khớp đề cương: (1) Phân tích & Dự đoán (ảnh trước/sau tiền xử lý, nhãn dự đoán,
độ tin cậy, thời gian dự đoán, Top-3), (2) So sánh 3 mô hình trên cùng ảnh kèm biểu đồ xác suất,
(3) Đánh giá & Hiệu quả tính toán (bảng so sánh Accuracy/Precision/Recall/Macro F1/thời gian train/latency/tham số,
heatmap Confusion Matrix, chỉ số từng lớp và Learning Curve theo epoch), và (4) Dữ liệu & Quy trình BRISC 2025.

## Gắn mô hình ONNX (phương án tương thích)

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn server:api --host 127.0.0.1 --port 8000
```

Với Windows PowerShell, kích hoạt bằng `.venv\Scripts\Activate.ps1`.
Tạo một thư mục cho mỗi mô hình, ví dụ `models/resnet50/`:

| File | Yêu cầu |
| --- | --- |
| `model.onnx` | Mô hình nhận batch 1, tensor float32 và trả bốn điểm; nếu xuất kèm external data, đặt các file đi kèm đúng vị trí |
| `model_config.json` | Mô tả đầu vào, thứ tự lớp và kiểu đầu ra |
| `metrics.json` | Tùy chọn. Ma trận số đếm của tập Test độc lập, đúng thứ tự nhãn |

Có thể sao chép hai mẫu trong `model_templates/` vào thư mục của mô hình, bỏ phần
`.example` trong tên file và điền thông số thực từ notebook. Ma trận mẫu rỗng
không được app chấp nhận như kết quả đánh giá.

Ví dụ `model_config.json` **chỉ minh họa định dạng**, không dùng nguyên giá trị nếu khác notebook:

```json
{
  "name": "ResNet50",
  "labels": ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"],
  "size": [224, 224],
  "resize": "bilinear",
  "channels": 3,
  "layout": "NCHW",
  "scale": 0.00392156862745098,
  "mean": [0.485, 0.456, 0.406],
  "std": [0.229, 0.224, 0.225],
  "output_type": "logits",
  "input_name": null,
  "output_name": null
}
```

- `size` là [rộng, cao]. Resize trực tiếp; hỗ trợ bilinear, bicubic, nearest và lanczos.
- Ảnh mặc định được chỉnh hướng EXIF rồi chuyển RGB hoặc xám; cấu hình `exif_transpose: false` tắt chỉnh hướng để khớp pipeline không xử lý EXIF. Chuẩn hóa theo `(pixel * scale - mean) / std` rồi chuyển bố cục NCHW hoặc NHWC. Nếu ONNX đã chứa bước chuẩn hóa thì dùng scale=1, mean=0 và std=1 cho từng kênh.
- `labels` phải theo đúng thứ tự vector đầu ra của chính mô hình. `output_type` là `logits` nếu cần softmax hoặc `probabilities` nếu mô hình đã trả xác suất.
- Đặt rõ tên input/output nếu model có nhiều output; app mặc định lấy cổng đầu tiên. Nếu notebook dùng crop, letterbox hoặc phép xử lý ngoài hợp đồng trên, bổ sung vào `predict()` trước khi đối chiếu.

Ví dụ `metrics.json` **chỉ minh họa cấu trúc**:

```json
{
  "test_set_id": "brisc-test-v1",
  "labels": ["Glioma", "Meningioma", "Pituitary Tumor", "No Tumor"],
  "confusion_matrix": [[9,1,0,0],[1,9,0,0],[0,0,9,1],[0,0,1,9]]
}
```

Hàng là nhãn thực, cột là nhãn dự đoán. App tính Accuracy, Precision Macro, Recall Macro và F1 Macro từ ma trận; khi mẫu số bằng 0, chỉ số tương ứng lấy 0. Dùng cùng test_set_id cho các mô hình đã đánh giá trên đúng cùng tập Test.

Sau khi chép file, chạy `python3 app.py --check-models` để kiểm tra file và cấu hình. Lệnh này không nạp ONNX. Chạy thêm `python app.py --verify-models` để thử nạp và suy luận trên ảnh tổng hợp; bước này kiểm tra đầu vào/đầu ra, chưa xác nhận độ chính xác. Tải lại trang, chuyển sang **Mô hình thật** và chọn ảnh kiểm tra. Đối chiếu điểm của cả bốn nhãn với notebook trên cùng ảnh trước khi demo. Gắn từng mô hình độc lập, không cần đợi đủ bốn. Nếu thiếu mô hình, thiếu file đánh giá hoặc suy luận lỗi, ứng dụng báo trạng thái tương ứng và không dùng kết quả giả lập để thay thế.

Ứng dụng chỉ chạy localhost. Ảnh không ghi xuống đĩa; ảnh đưa vào chế độ thật được gửi từ trình duyệt đến tiến trình Python trên máy đang chạy app. Đây là ứng dụng nghiên cứu, không dùng để chẩn đoán.

## Mã nguồn trên GitHub

Chạy ứng dụng cục bộ theo hướng dẫn trên. Giữ checkpoint, ảnh MRI và dữ liệu huấn luyện ngoài Git.

## Chạy thử trước buổi demo

- Mở bản chính, kiểm tra ba màn hình Phân tích ảnh, So sánh mô hình và Đánh giá.
- Dùng hình mô phỏng để thử Top-3 và bảng so sánh, sau đó chuyển sang Mô hình thật.
- Chuẩn bị ảnh JPG/PNG được phép chia sẻ từ tập test, ghi lại nhãn thật và kết quả notebook.
- Chạy cùng ảnh qua ba checkpoint, đối chiếu kết quả và mở Confusion Matrix trên tập test.
- Quay một lượt thao tác 60–90 giây sau khi checkpoint thật chạy ổn để dùng dự phòng.

## Kiểm thử phần demo

```sh
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

Các test sử dụng một mô hình ONNX bốn đầu ra được tạo tạm để kiểm tra kết nối API,
kiểm tra ảnh PNG/JPEG, ảnh lỗi và quá dung lượng, ảnh sau resize, thứ tự nhãn,
tổng xác suất, so sánh khi thiếu hai checkpoint và trạng thái có/thiếu metrics.
Test này không xác nhận độ chính xác MRI hoặc khả năng nạp checkpoint của nhóm.

Dùng ID thư mục `resnet50`, `efficientnet_b0` và `swin` để bảng so sánh hiển thị
đủ ba vị trí kể cả khi còn thiếu checkpoint. Trình xem ảnh sau tiền xử lý hiển thị
bản đã resize trước khi chuẩn hóa tensor. Chế độ minh họa không hiển thị số liệu
đánh giá nghiên cứu. Mặc định PyTorch ưu tiên CUDA, sau đó MPS rồi CPU.
Nếu gặp phép toán chưa được hỗ trợ trên MPS, khởi động với `NEUROSCAN_DEVICE=cpu`.

## Gắn 3 checkpoint PyTorch của nhóm

Gói này có sẵn cấu hình (`model_config.json`) và chỉ số đánh giá (`metrics.json`) của cả 3 mô hình
(`resnet50`, `efficientnet_b0`, `swin`). Đặt các file `resnet50_best.pth`, `efficientnet_b0_best.pth`,
`swin_tiny_best.pth` cạnh `Mo_NeuroScan.command` (hoặc chép trực tiếp thành `model.pth` trong từng
thư mục tương ứng dưới `models/`), rồi chạy `python app.py --verify-models`. Tải lại giao diện và chọn **Mô hình thật**.
Các file checkpoint được bàn giao riêng; không đưa vào Git.
