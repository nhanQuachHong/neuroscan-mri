# Báo cáo khoa học LaTeX (IEEE Conference Template) — NeuroScan MRI

Thư mục này chứa bản báo cáo LaTeX hoàn chỉnh cho đồ án môn **Khai phá Dữ liệu (Data Mining Project – NLU, Sem. 1, 2026–2027)** theo đúng mẫu hội nghị IEEE (`IEEEtran`).

## Tệp tin trong thư mục
- `main.tex`: Toàn bộ báo cáo (Tóm tắt, 5 mục chính, 10 tài liệu tham khảo và 2 Phụ lục). Toàn bộ 5 sơ đồ/biểu đồ trong phần nội dung chính (Flowchart, Phân bố lớp, Pretrained vs. From Scratch, Learning Curves, 3 Ma trận nhầm lẫn) được vẽ bằng vector **TikZ / PGFPlots**.
- `figures/`: 4 ảnh MRI thật từ tập Test BRISC 2025 (`mri_glioma.jpg`, `mri_meningioma.jpg`, `mri_no_tumor.jpg`, `mri_pituitary.jpg`) minh họa cho Phụ lục B và ca ví dụ suy luận `00487`.
- `overleaf_upload.zip`: Gói nén sẵn gồm `main.tex` + `figures/` để tải thẳng lên Overleaf.

## Cách biên dịch nhanh trên Overleaf (khuyên dùng)
1. Vào [Overleaf](https://www.overleaf.com/) → **New Project** → **Upload Project** → chọn tệp `overleaf_upload.zip`.
2. Giữ trình biên dịch mặc định **pdfLaTeX** (Menu → Compiler → `pdfLaTeX`) và nhấn **Recompile**.
   - Tệp đã cấu hình sẵn `inputenc` (UTF-8), `fontenc` (`T1,T5`) và `babel` (`vietnamese`), không cần cài font ngoài.

## Trạng thái hoàn thiện
- Đã điền đầy đủ họ tên và MSSV của 6 thành viên trong `main.tex` (Phụ lục A, Bảng `tab:teamwork`).
- Kiểm tra lại tỷ lệ % đóng góp của 6 thành viên (hiện tính theo tỷ lệ ngày công trong bảng phân công: 15% / 19% / 13% / 13% / 19% / 21%) và bổ sung thông tin nhóm/lớp/email nếu giảng viên yêu cầu.
