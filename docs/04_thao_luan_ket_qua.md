# Thảo luận kết quả

## Quan sát chính
- MLP cải thiện rõ rệt so với logistic regression trong thiết lập thực nghiệm chính.
- Các lớp hiếm (ví dụ bus/walk trong báo cáo) vẫn là điểm khó do mất cân bằng dữ liệu.
- Một số lớp có hành vi tương đồng (bike/ebike, car/motorbike) dễ gây nhầm lẫn dự đoán.

## Hàm ý chuyên môn
- Sở hữu phương tiện và đặc trưng quãng đường/thời gian là nhóm biến có sức phân tách cao.
- Thái độ và nhận thức chính sách có vai trò điều chỉnh hành vi, đặc biệt trong kịch bản thay đổi chính sách đô thị.

## Hạn chế
- Chưa khai thác đầy đủ cấu trúc không gian OD trong kiến trúc mô hình.
- Chưa triển khai lớp giải thích mô hình hệ thống (SHAP/LIME).

## Hướng mở rộng
- Bổ sung xử lý imbalance nâng cao (SMOTE + calibration)
- Tăng cường đặc trưng không gian
- Thử nghiệm GNN/Attention cho dữ liệu hành vi có phụ thuộc vùng
