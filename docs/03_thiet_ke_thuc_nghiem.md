# Thiết kế thực nghiệm

## Bài toán
Phân loại đa lớp `mode_choice` từ tập đặc trưng nhân khẩu học, hành vi, thái độ và sở hữu phương tiện.

## Tiền xử lý
- Loại các cột định danh/tọa độ không dùng trực tiếp trong cấu hình baseline
- Chia train/test theo stratified split
- Xử lý thiếu dữ liệu bằng `SimpleImputer`
- Chuẩn hóa biến số bằng `StandardScaler`
- Mã hóa biến phân loại bằng `OneHotEncoder`

## Mô hình
- Baseline: `LogisticRegression`
- Neural: `MLPClassifier(hidden_layer_sizes=(128,64), activation='relu', solver='adam', early_stopping=True)`

## Đánh giá
- `Accuracy`
- `F1-macro`
- `Confusion matrix`
- `Classification report` theo từng lớp
