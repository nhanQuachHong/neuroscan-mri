# Notebooks huấn luyện (Google Colab)

- `Resnet50_MRI_pipeline_colab.ipynb`: notebook huấn luyện trên Google Colab (đã xóa đầu ra và hình nhúng để giữ dung lượng nhẹ trên GitHub).
- Mã nguồn huấn luyện dùng chung cho cả 3 mô hình (`resnet50`, `efficientnet_b0`, `swin_tiny`) nằm tại [../training/mri_pipeline/](../training/mri_pipeline/README.md).
- Tập chia chính thức `split.csv` (4.118 train / 727 val / 985 test) và toàn bộ kết quả đánh giá của cả 3 mô hình (Pretrained ImageNet & From Scratch) được lưu tại [../reports/](../reports/README.md).
- Các file trọng số `models/*/model.pth` được cài cục bộ và không đưa vào Git. Để đối chiếu kỹ thuật cả 3 checkpoint với mã nguồn huấn luyện, chạy:

```sh
python scripts/verify_pipeline.py --model all --report verification/all_models_pipeline.json
```
