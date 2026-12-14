# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603608
- **Họ và tên:** Nguyễn Tuấn Dũng
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Năm dự đoán được ghi ở CP0 trước lần chạy thí nghiệm đầu tiên.

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall có thể tăng giả vì các khung liền nhau cùng cảnh xuất hiện ở cả hai tập. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Dự đoán Recall đêm mưa tăng nhẹ nhờ thêm ca hiếm, Recall ban ngày giảm do nhiễu nhãn và giảm trọng số dữ liệu thật. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Nếu mỗi khung có cùng trọng số 15 thì ESS của riêng nhóm này vẫn là 24. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp log thật có lợi hơn vì giữ lại các kênh mang tín hiệu phân lớp. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | F1 day_clear giảm là dấu hiệu cảnh báo. Cần xem cả precision vì báo động giả có thể tăng ngay cả khi Recall cao. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

Khi tách theo cảnh, v1 đạt Recall ban ngày **98,33%**, đêm mưa **70,00%**, macro Recall **89,58%**. Recall toàn tập đạt 92,16% vì riêng nhóm ngày quang đã chiếm 360/612 khung, còn nhóm đêm mưa chỉ có 120 khung. Trung bình đều theo lát cắt giúp nhìn rõ hơn ảnh hưởng của nhóm yếu.

Khi tách theo khung, Recall đêm mưa lên **90,91%**, tức optimism_gap = +20,91 điểm phần trăm. Cả 432 khung kiểm định đều thuộc 216 cảnh đã có trong tập huấn luyện. Các khung gần nhau có chung nền và góc nhìn nên mô hình dễ nhận ra đặc trưng của cảnh quen. Tách theo cảnh đưa số cảnh chung về 0. Hai tập có kích thước khác nhau nên mức chênh quan sát còn phụ thuộc vào thành phần mẫu.

![Recall theo lát cắt](../results/fig_cp1_slices.png)

## 3. Phễu làm sạch và cỡ mẫu hiệu dụng (CP2–CP3)

| Bước | Còn lại | Giải thích |
|---|---:|---|
| Dữ liệu sinh ban đầu | 640 | Chưa kiểm chứng nhãn |
| Kiểm chứng nhãn | 426 | Loại lần lượt 71 thiếu vật, 71 lệch hộp, 72 có vật chưa gán nhãn |
| Đối chiếu tập kiểm định | 407 | Loại 19 mẫu có độ tương đồng cosine từ 0,95 trở lên |
| Khử trùng nội bộ | 318 | Loại thêm 89 mẫu gần trùng với mẫu đã giữ |
| Thí nghiệm giới hạn ngân sách | 140 | Ưu tiên xác suất gần 0,5 và dành tối thiểu 56 suất mỗi lớp nếu đủ mẫu |

Trên phần kiểm tay, cả 39 mẫu được giữ đều sạch và toàn bộ mẫu lỗi bị loại. Precision và Recall loại lỗi cùng đạt 100% trong phần này. Vẫn cần kiểm tra thêm trước khi suy rộng sang cả lô. CP5 dùng đủ 318 mẫu đã làm sạch, còn 140 là kết quả thí nghiệm chọn mẫu riêng.

Tập huấn luyện thực tế có 672 khung khác và 12 khung đêm mưa. Lặp nhóm hiếm 15 lần tạo 852 lượt. ESS Kish = 852² / (672 + 12 × 15²) = **215,27**, chỉ bằng 25,27% so với ESS 852 của 852 mẫu độc lập đồng trọng số. Lặp lại làm tăng ảnh hưởng của cùng 12 khung nhưng giữ nguyên số tình huống quan sát được.

![Số mẫu sau từng bước](../results/fig_cp3_funnel.png)

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

Trong 420 mẫu mô phỏng, 9 mẫu có giá trị không hữu hạn và 4 mẫu vượt ngưỡng biên độ 20. Sau khi loại chúng, còn 407 mẫu. Log thật cho dropout_p = **0,223214** và mean_l2_gap = **8,280128**.

| Cấu hình | Recall đêm mưa | Recall ban ngày |
|---|---:|---:|
| real_only | 70,00% | 98,33% |
| raw_sim | 51,67% | 67,78% |
| wide_dr | 68,33% | 97,22% |
| targeted_dr | 96,67% | 97,78% |

Dữ liệu mô phỏng thô lệch thang đo và thiếu hiện tượng mất tín hiệu nên ranh giới học được dễ lệch trên dữ liệu thật. Wide DR làm rớt 78% tín hiệu, cao hơn nhiều so với 22,32% quan sát được. Nhiễu biên độ ±340% còn có thể đảo dấu đặc trưng. Targeted DR khớp trung bình và độ lệch chuẩn từng kênh đang hoạt động, rồi mới mô phỏng dropout để tránh tính ảnh hưởng của số 0 hai lần. Recall đêm mưa cao hơn Wide DR 28,34 điểm phần trăm theo bảng đã làm tròn.

![So sánh các cấu hình mô phỏng](../results/fig_cp4_sim_dr.png)

## 5. Tỷ lệ trộn, hiệu chuẩn và bàn giao det-v2 (CP5)

| Cùng tổng trọng số 684, ngưỡng 0,50 | Recall đêm mưa | F1 ban ngày |
|---|---:|---:|
| v1, α = 0 | 70,00% | 97,79% |
| Lặp khung thật ×15 | 91,67% | 95,56% |
| Trộn thô, α = 0,30 | 48,33% | 81,64% |
| Lọc và Targeted DR, α = 0,30 | 96,67% | 95,39% |
| Lọc và Targeted DR, α* = 0,45 | 98,33% | 93,99% |

Với mức giảm tối đa 4 điểm phần trăm, F1 ngày phải đạt ít nhất 93,79% và Recall ngày ít nhất 94,33%. Tỷ lệ 0,45 cho Recall đêm mưa cao nhất trong nhóm đạt cả hai điều kiện, với Recall ngày 95,56%. Hai tỷ lệ 0,65 và 0,85 bị loại vì F1 ngày chỉ còn 91,60% và 84,55%.

Đường chấm trên tập lẫn mẫu sinh tăng từ 93,24% ở α = 0,45 lên 97,30% ở 0,65 dù Recall đêm mưa thật giữ nguyên. Đánh giá trên dữ liệu cùng nguồn sinh ưu ái mô hình học đặc trưng của nguồn đó và bỏ qua tổn thất ban ngày.

![Ảnh hưởng của tỷ lệ trộn](../results/fig_cp5_mixing.png)

**Sau hiệu chuẩn**, ngưỡng 0,60 cho FPR ngày 5,00%, ECE 0,048475, F1 đêm mưa 99,16% và Recall đêm mưa 98,33%. Theo candidate_v2.json, precision ngày đạt 94,92%, F1 ngày 94,12% nhưng Recall ngày còn 93,33%. Mức giảm 5 điểm phần trăm so với v1 vượt giới hạn ban đầu. Bước hiệu chuẩn chỉ ràng buộc FPR ngày nên phải kiểm tra lại cả hai điều kiện trước khi phát hành.

### Bốn lỗi đã sửa

| Lỗi | Vị trí | Hậu quả và cách sửa |
|---|---|---|
| B1 | audit.optimism_gap | Trừ ngược làm mức tăng giả mang dấu âm. Lấy leaky trừ honest. |
| B2 | label_trust.box_area | Cạnh âm gây diện tích sai, kể cả dương giả khi cả hai cạnh đảo. Chặn từng chiều ở 0. |
| B3 | sim_adapt.channel_mean_std | Thống kê chung làm mất khác biệt giữa các kênh. Tính theo trục mẫu và chặn độ lệch chuẩn ở 1e-6. |
| B4 | mixing.expected_calibration_error | Trung bình đều khiến khoảng ít mẫu có ảnh hưởng quá lớn. Nhân sai số mỗi khoảng với tỷ lệ mẫu thuộc khoảng đó. |

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

1. **Đúng hướng.** Recall đêm mưa tăng 20,91 điểm khi toàn bộ khung kiểm định có cảnh trùng với tập huấn luyện.
2. **Sai ở đêm mưa, đúng ở ban ngày.** Để tách riêng tác động của gen_pool, chạy thêm phép trộn 30% chỉ với mẫu sinh chưa lọc, dùng honest split và ngưỡng 0,50. Recall đêm mưa giảm từ 70% xuống 31,67%, ngày từ 98,33% xuống 97,78%. Có tới 214 mẫu bị cổng nhãn loại. Đối chứng trộn thô ở CP5 còn chứa cả mô phỏng chưa thích nghi nên cho kết quả khác.
3. **Đúng về ESS.** Với giả định 24 khung, ESS riêng nhóm bằng 360² / (24 × 15²) = 24. Dữ liệu cá nhân có 12 khung hiếm, ESS toàn tập chỉ đạt 215,27 trên 852 lượt.
4. **Đúng.** Khớp thống kê log thật cho Recall đêm mưa 96,67% so với 68,33% khi thêm nhiễu rộng.
5. **Đúng.** Ở α = 0,85, Recall đêm mưa đạt 100% nhưng F1 ngày mất 13,24 điểm phần trăm. Recall ngày cũng giảm xuống 86,67%.

**Day 28.** Giữ det-v2 ở mức ứng viên. Trên tập hiệu chuẩn, thử lại cả α = 0,30 và 0,45 với đồng thời ba điều kiện FPR ngày ≤ 5%, F1 ngày ≥ 93,79% và Recall ngày ≥ 94,33%. Khóa cấu hình trước khi phát lại log thật từ các cảnh mới. So sánh v1 và v2 trên cùng tuyến trong vòng kín, ghi số lần bỏ sót người đi bộ, xe đạp và phanh nhầm theo từng điều kiện. Nếu không đạt điều kiện ban ngày, tiếp tục dùng v1 và bổ sung các cảnh gây lỗi.
