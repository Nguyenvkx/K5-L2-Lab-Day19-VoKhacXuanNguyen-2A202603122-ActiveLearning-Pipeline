# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (cấu hình chuẩn: 50 epoch, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** `30` ảnh (`R04`, `R05`, `R06`), tổng `103` box gồm `car`: `78`, `truck`: `15`, `pedestrian`: `10`.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `tools/al.py init` để lấy `20` ảnh từ pool, phân bố đều trên 7 đoạn ghi (`R01`–`R03`, `R07`–`R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh) và cách nhau tối thiểu 3 giây nhằm tăng đa dạng bối cảnh ánh sáng và góc nhìn ngay ở tập train đầu (`65` box: `47 car`, `11 pedestrian`, `7 truck`).
- **Quy ước tôi tự thêm khi gán nhãn:** Giữ nguyên theo [docs/GUIDELINE.md](docs/GUIDELINE.md): bỏ qua dải nắp capo sát đáy ảnh, bỏ vật cao dưới `16 px` và bóng phản chiếu; xe bị cắt ở mép ảnh (ví dụ `d19_129.jpg`) vẫn gán nếu còn nhận rõ lớp, box dừng đúng mép ảnh.

## 2. Kết quả từng phase

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.622 | 0.724 | 0.689 | 0.706 | 0.775 | 0.386 | 0.706 |
| round0 | 20 | 0.530 | 0.755 | 0.718 | 0.736 | 0.826 | 0.086 | 0.679 |
| round1 | 35 | 0.522 | 0.768 | 0.738 | 0.752 | 0.819 | 0.059 | 0.688 |
| round2 | 50 | 0.530 | 0.768 | 0.738 | 0.752 | 0.819 | 0.081 | 0.691 |

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 65 / 4 / 1 / 6 / 2 | `d19_129.jpg` (`uncertainty = 0.9625`, `10` box ứng viên `conf >= 0.05` so với `7` box thật): hàng xe đỗ nối đuôi trong vùng bóng râm tối và một xe tải bị cắt sát mép trái ảnh. |
| round2 | 15 / 15 | 33 / 6 / 0 / 2 / 6 | `d19_091.jpg` (`uncertainty = 0.7927`, `5` box ứng viên so với `3` box thật): ngược sáng mạnh kèm bóng cây loang trên mặt đường, xe ở xa kích thước nhỏ (~19–21 px) và thùng rác dễ gây nhiễu ở mép phải. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:** So với `baseline`, model `round2` tăng **Precision** (`0.724 -> 0.768`), **Recall** (`0.689 -> 0.738`) và **F1** (`0.706 -> 0.752`). Tuy nhiên **mAP50** giảm từ `0.622` xuống `0.530` do bị lớp `truck` kéo xuống.
- **Lớp cải thiện nhiều nhất và kém nhất:**
  - **`car` cải thiện tốt nhất:** AP50 tăng `0.775 -> 0.819` (TP tăng `60 -> 68`, FN giảm `18 -> 10`, F1 đạt `0.829`), nhờ `car` chiếm đa số trong 50 ảnh train (`141` box).
  - **`pedestrian` tăng ổn định về F1:** tuy AP50 giảm nhẹ (`0.706 -> 0.691`), TP tăng `5 -> 6` và FP giảm `3 -> 1`, giúp F1 tăng mạnh `0.556 -> 0.706`.
  - **`truck` kém nhất:** AP50 giảm mạnh `0.386 -> 0.081` (TP giảm `6 -> 2`, FN tăng `9 -> 13`). Nguyên nhân do tập train chỉ có `22` box `truck` (`7` ở round0, `11` ở round1, `4` ở round2), trong khi `freeze=23` chỉ train đầu phát hiện nên model thường nhận nhầm `truck` trên test thành `car` (như tại `d19_037.jpg`, `d19_070.jpg`, `d19_220.jpg`).
- **Lỗi theo ID ảnh (tại `round2`):**
  - **Bỏ sót (FN):** `d19_035.jpg` có `1` box `car` (`[187, 148, 204, 165]`, cao `17 px`) ở ngã tư xa, kích thước sát ngưỡng `16 px` nên model không phát hiện (`Pred = 0`).
  - **Nhận nhầm (FP):** `d19_267.jpg` có `0` box thật, nhưng model dự đoán nhầm `1` `truck` (`conf = 0.3273`, `[384.1, 151.5, 452.7, 212.5]`) do cụm thùng rác tối màu và hình khối vuông bên lề phải giống đuôi/thùng xe tải.
- **Ảnh model chọn khác gì vòng 0:** Vòng 0 lấy đều theo đoạn ghi nên có nhiều khung hình thoáng, ít chồng lấn. Từ vòng 1–2, model chủ động kéo về các khung hình ngược sáng, bóng râm đậm, xe ở xa gần ngưỡng `16 px` hoặc có nhiều xe nối đuôi dễ tạo box trùng và nhiễu nền.

## 5. Giới hạn

- **Giới hạn của bộ test:** `30` ảnh chỉ lấy từ 3 đoạn ghi (`R04`, `R05`, `R06`) với số mẫu `truck` (`15` box) và `pedestrian` (`10` box) nhỏ, khiến AP50 của hai lớp này nhạy cảm mạnh chỉ với vài box sai/sót hoặc nhầm lẫn giữa `car` và `truck`.
- **Điểm dừng và hướng mở rộng:** Tôi dừng ở `round2` vì đã hoàn thành đủ các vòng bắt buộc theo rubric (`50` ảnh train) và thấy các chỉ số tổng thể (`Precision`, `Recall`, `F1`) đã bão hòa giữa `round1` và `round2`. Nếu có thêm 2 giờ, tôi sẽ làm thêm vòng 3 ưu tiên các khung hình chứa `truck` và `pedestrian`, đồng thời mở khóa thêm lớp backbone (giảm `freeze` trên nhánh thí nghiệm riêng) để tách tốt hơn ranh giới đặc trưng giữa `car` và `truck`.
