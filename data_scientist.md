## Tên dự án
Ứng dụng Mạng Neural trong Dự báo Hành vi Lựa chọn Phương tiện Di chuyển tại Hà Nội.

## Bối cảnh
Đề tài được triển khai trong học phần Đại số ma trận cho Khoa học Dữ liệu, tập trung vào bài toán dự báo hành vi di chuyển đô thị trên dữ liệu khảo sát quy mô lớn của dự án UTM-Hanoi.

## Vấn đề nghiên cứu
Bài toán dự báo mode choice mang bản chất phân loại đa lớp với cấu trúc dữ liệu dị thể (biến số, biến phân loại, biến thái độ). Thách thức chính là:
- Quan hệ phi tuyến giữa các biến hành vi và nhận thức
- Mất cân bằng lớp giữa các nhóm phương tiện
- Nhu cầu cân bằng giữa độ chính xác dự báo và năng lực diễn giải

## Phương pháp triển khai
- Thiết kế pipeline tiền xử lý chuẩn cho dữ liệu hỗn hợp:
  - Imputation cho missing value
  - Chuẩn hóa biến số (StandardScaler)
  - One-hot encoding cho biến phân loại
- Xây dựng mô hình so sánh:
  - Logistic Regression (baseline tuyến tính)
  - MLP (2 hidden layers, ReLU, Adam, early stopping)
- Đánh giá bằng các chỉ số:
  - Accuracy
  - F1-macro
  - Confusion Matrix theo từng lớp

## Kết quả kỹ thuật
Trong cấu hình thực nghiệm của báo cáo:
- MLP đạt Accuracy khoảng 0.80 và F1-macro 0.77
- Baseline Logistic Regression đạt Accuracy khoảng 0.68 và F1-macro 0.64

Kết quả khẳng định lợi thế của mô hình neural trong việc học tương tác đa chiều giữa nhân khẩu học, sở hữu phương tiện, đặc trưng chuyến đi và thái độ chính sách.

## Đóng góp chuyên môn
- Chuyển hóa lý thuyết từ đại số ma trận, tối ưu hóa và hồi quy sang bài toán ML thực tế
- Thiết kế quy trình thực nghiệm có thể tái lập và so sánh mô hình có hệ thống
- Diễn giải kết quả theo hướng hỗ trợ quyết định trong quy hoạch giao thông đô thị

## Từ khóa năng lực
`Machine Learning`, `Neural Network (MLP)`, `Travel Behavior Modeling`, `Feature Engineering`, `Model Evaluation`, `Data-driven Policy Analysis`, `Python`, `scikit-learn`

## Định hướng phát triển
- Tăng cường đặc trưng không gian và mô hình hóa theo vùng OD
- Kết hợp phương pháp giải thích mô hình (SHAP/LIME)
- Kiểm thử các kiến trúc nâng cao cho bài toán hành vi giao thông
