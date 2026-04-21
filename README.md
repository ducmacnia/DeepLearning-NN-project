# Ứng dụng Mạng Neural trong Dự báo Nhu cầu Đi lại tại Hà Nội

## 1. Mục tiêu dự án
Dự án xây dựng và đánh giá mô hình học máy cho bài toán **dự báo lựa chọn phương tiện di chuyển** (mode choice) của người dân Hà Nội, dựa trên dữ liệu khảo sát hành vi giao thông quy mô lớn thuộc dự án UTM-Hanoi.

Trọng tâm kỹ thuật là so sánh:
- Mô hình tuyến tính: `Logistic Regression` (baseline)
- Mô hình phi tuyến: `Multilayer Perceptron (MLP)`

Mục tiêu khoa học là kiểm chứng giả thuyết: các quan hệ phi tuyến giữa đặc điểm nhân khẩu học, sở hữu phương tiện, thái độ và bối cảnh di chuyển có thể được mô hình neural học tốt hơn so với mô hình thống kê cổ điển.

## 2. Dữ liệu và phạm vi
- Quy mô khảo sát: hơn 26.000 quan sát
- Biến mục tiêu: `mode_choice` (đa lớp)
- Nhóm đặc trưng chính:
  - Nhân khẩu học
  - Sở hữu phương tiện
  - Hành vi/tần suất di chuyển
  - Thái độ, nhận thức chính sách giao thông
  - Đặc trưng quãng đường và thời gian di chuyển

Lưu ý: dữ liệu gốc khảo sát không đi kèm trong repo vì lý do quyền sử dụng và bảo mật.

## 3. Kết quả chính
Theo thiết kế thực nghiệm trong báo cáo cuối kỳ:
- `Logistic Regression`: Accuracy ~0.68, F1-macro ~0.64
- `MLP`: Accuracy ~0.80, F1-macro ~0.77

Kết quả cho thấy mô hình MLP khai thác tốt hơn cấu trúc phi tuyến của dữ liệu hành vi di chuyển.

## 4. Cấu trúc thư mục
```text
repo_neural_mode_choice_hanoi/
├── data/
├── docs/
├── notebooks/
├── references/
├── reports/
├── src/
├── .gitignore
├── data_scientist.md
└── requirements.txt
```

## 5. Tái lập thí nghiệm
### 5.1 Cài đặt
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 5.2 Chuẩn bị dữ liệu
Đặt file CSV đầu vào tại `data/raw/` và đảm bảo có cột mục tiêu `mode_choice`.

Ví dụ: `data/raw/utm_hanoi_mode_choice.csv`

### 5.3 Huấn luyện và đánh giá
```bash
python src/train_baseline_mlp.py \
  --input data/raw/utm_hanoi_mode_choice.csv \
  --target mode_choice \
  --output-dir data/processed
```

Script sẽ:
- Tiền xử lý tự động (imputation, scale, one-hot)
- Huấn luyện Logistic Regression và MLP
- In Accuracy, F1-macro, classification report
- Xuất confusion matrix vào thư mục output

## 6. Tài liệu đi kèm
- Notebook thực nghiệm: `notebooks/01_du_doan_nhu_cau_di_lai.ipynb`
- Báo cáo học thuật: `reports/bao_cao_cuoi_ky_nhom11.docx`
- Slide lý thuyết nền tảng: `references/slides/`
- Phân tích học thuật tổng hợp: `docs/`

## 7. Định hướng mở rộng
- Xử lý mất cân bằng lớp bằng SMOTE/class weighting nâng cao
- Bổ sung đặc trưng không gian (OD, distance-to-PT theo vùng)
- Nâng cấp mô hình sang kiến trúc có khả năng giải thích và học ngữ cảnh không gian (SHAP + GNN/Attention)
