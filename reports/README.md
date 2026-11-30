# Báo cáo huấn luyện & chia dữ liệu (BRISC 2025)

Thư mục này lưu giữ nguyên vẹn các file kết quả phi trọng số (JSON, CSV, log, biểu đồ) được nhóm bàn giao để phục vụ đối chiếu, so sánh và viết báo cáo đồ án. Các file trọng số `.pth` và ảnh MRI không đưa vào Git.

## 1. Dữ liệu & chia tập (`data_split/`)

Nguồn: `son_outputs/` (kiểm tra trùng lặp, lỗi ảnh và chia tập chính thức trên 6.000 ảnh BRISC 2025).

- `split.csv`: 5.830 ảnh sau khi loại trùng lặp (**train = 4.118**, **val = 727**, **test = 985**).
- `class_distribution.csv`, `class_distribution.png`: phân bố 4 lớp (`glioma`, `meningioma`, `no_tumor`, `pituitary`).
- `duplicates.csv`: 170 dòng trùng lặp đã phát hiện.
- `errors.csv`: 0 ảnh lỗi.
- `image_stats.csv`: thống kê kích thước/kênh ảnh.

## 2. Kết quả chính thức — Transfer Learning Pretrained ImageNet (`pretrained/`, đang gắn trong app)

Cả 3 mô hình được huấn luyện theo đúng đề cương (`no_pretrained: false`, 3 epoch đầu đóng băng backbone, `CrossEntropyLoss` có class weights, seed 42) và đánh giá trên **đúng cùng 985 ảnh Test** từ `split.csv`:

| Mô hình | Thư mục app | Best / Tổng epoch | Test Accuracy | Precision Macro | Recall Macro | F1 Macro | Tham số | Train (phút) | Latency (batch=1, T4) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Swin-Tiny** (`timm`) | `models/swin` | 13 / 18 | **97,56%** | **96,70%** | **97,94%** | **97,24%** | 27,52M | 12,2 | 13,03 ms |
| **EfficientNetB0** | `models/efficientnet_b0` | 20 / 25 | 97,06% | 96,16% | 97,51% | 96,72% | **4,01M** | 14,4 | 8,22 ms |
| **ResNet50** | `models/resnet50` | 9 / 14 | 95,43% | 93,98% | 96,07% | 94,65% | 23,52M | **7,0** | **6,68 ms** |

## 3. Thực nghiệm đối chiếu — Train From Scratch (`from_scratch/`)

Toàn bộ 3 mô hình cũng được chạy đối chứng không dùng trọng số pretrained (`no_pretrained: true`, `freeze_epochs: 0`) trên cùng 985 ảnh Test:

| Mô hình | Thư mục báo cáo | Best / Tổng epoch | Test Accuracy | Precision Macro | Recall Macro | F1 Macro | Tham số | Train (phút) | Latency (batch=1, T4) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **EfficientNetB0 (from scratch)** | `from_scratch/efficientnet_b0/` | 46 / 56 | 95,23% | 93,91% | 95,86% | 94,59% | 4,01M | 31,2 | 11,84 ms |
| **ResNet50 (from scratch)** | `from_scratch/resnet50/` | 53 / 60 | 95,13% | 94,38% | 95,82% | 94,96% | 23,52M | 35,8 | 5,89 ms |
| **Swin-Tiny (from scratch)** | `from_scratch/swin_tiny/` | 4 / 14 | 70,46% | 71,63% | 72,31% | 71,20% | 27,52M | 9,4 | 12,99 ms |

> [!NOTE]
> So sánh hai bảng trên cùng ngân sách 60 epoch (From Scratch) cho thấy rõ vai trò của **Transfer Learning (Pretrained ImageNet)** trên tập dữ liệu y khoa quy mô vừa (~4.118 ảnh train): hai mô hình CNN đều hội tụ nhanh hơn rõ rệt (ResNet50 nhanh gấp 5,1 lần từ 35,8 xuống 7,0 phút; EfficientNetB0 nhanh gấp 2,2 lần và tăng +1,83% Accuracy); đặc biệt **Swin Transformer** tăng từ **70,46%** lên **97,56%** (+27,10 điểm phần trăm) do kiến trúc Transformer cần đặc trưng tiền huấn luyện để bù đắp việc thiếu inductive bias của CNN trên tập dữ liệu nhỏ.
