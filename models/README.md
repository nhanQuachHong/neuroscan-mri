Mỗi mô hình nằm trong một thư mục có ID tương ứng (`resnet50`, `efficientnet_b0`, `swin`),
chứa `model_config.json`, tùy chọn `metrics.json` và file trọng số cục bộ `model.pth` (hoặc `model.onnx`).
Thư mục `templates/` chứa các file JSON mẫu để tham khảo cấu trúc. Các file trọng số `.pth`/`.onnx`
được bỏ qua trong `.gitignore`. Xem `README.md` ở thư mục gốc.
