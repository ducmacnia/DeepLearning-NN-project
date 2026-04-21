# Tổng quan học thuật của đồ án

## Câu hỏi nghiên cứu
1. Mô hình neural có cải thiện chất lượng dự báo mode choice so với mô hình tuyến tính hay không?
2. Nhóm biến nào chi phối mạnh nhất quyết định lựa chọn phương tiện?
3. Kết quả mô hình có thể hỗ trợ gì cho phân tích chính sách giao thông đô thị?

## Luận điểm khoa học
Hành vi lựa chọn phương tiện không chỉ phụ thuộc vào các quan hệ tuyến tính, mà là tổ hợp tương tác đa yếu tố gồm điều kiện kinh tế - xã hội, sở hữu phương tiện, quãng đường, thời gian di chuyển, nhận thức rủi ro và thái độ với chính sách.

Do đó, mô hình MLP được lựa chọn để biểu diễn các quan hệ phi tuyến và tương tác bậc cao mà logistic regression khó nắm bắt đầy đủ.

## Kết luận cốt lõi
Trên thiết kế thực nghiệm cuối kỳ, MLP cho kết quả dự báo tốt hơn baseline tuyến tính, đồng thời cho thấy tính phù hợp của hướng tiếp cận data-driven trong nghiên cứu hành vi giao thông đô thị tại Việt Nam.
