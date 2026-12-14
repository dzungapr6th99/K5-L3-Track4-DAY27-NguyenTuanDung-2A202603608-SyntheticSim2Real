# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

OpenAI Codex đã đọc yêu cầu, đề xuất năm dự đoán trước thí nghiệm, triển khai các hàm CP1–CP5 và thử thách mở, sửa B1–B4, chạy kiểm thử, phân tích kết quả và soạn báo cáo cùng bản khai này. Phạm vi hỗ trợ bao gồm viết mã và nội dung báo cáo, vượt các ví dụ hỗ trợ cú pháp, khái niệm và đọc lỗi trong nội quy.

## 2. Kiểm chứng độc lập

Các phép đối chiếu sau do Codex thực hiện. Chưa có xác nhận học viên đã tự chạy lại.

- Đếm trực tiếp slice_id trên các hàng ngoài honest_val_mask trong real_pool.npz thu được 504, 96, 72 và 12 khung. Tính riêng bằng số học cho ESS = (672 + 12 × 15)² / (672 + 12 × 225) = 215,274021, khớp cp3_curation.json. Con số 24 trong câu dự đoán là tình huống giả định.
- Dự đoán ban đầu của Codex về lợi ích của gen_pool thô bị bác bỏ. Dùng make_same_budget_mix với α = 0,30, chỉ ghép gen_pool với tập thật, huấn luyện train_detector_head và lấy trung bình dự đoán nhị phân trên các mẫu dương đêm mưa thật cho 31,67%, thấp hơn 70% ban đầu. So sánh này tách được ảnh hưởng của việc thêm cả sim_pool trong đối chứng CP5.
- Đối chiếu cp5_mixing.json với candidate_v2.json cho thấy Recall ngày giảm từ 95,56% xuống 93,33% sau khi đổi ngưỡng. Vì vậy, cần kiểm tra lại từng chỉ số bảo vệ ở chính ngưỡng dự kiến sử dụng, kể cả khi phép chọn α đã đạt.
