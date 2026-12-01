# Báo cáo Day 17

`n_train = 55000` cho mọi lượt, 2 epoch, CPU, torch 2.14.1+cpu. Mọi số liệu lấy từ `results.csv`. Accuracy ghi theo %, kèm trung bình ± độ lệch chuẩn qua seed 0, 1, 2.

## 1. MLP và CNN

| Model | Tham số | val_acc qua 3 seed | test_acc qua 3 seed |
|---|---:|---:|---:|
| raw_mlp | 50,890 | 95.26 ± 0.37 | 95.83 ± 0.34 |
| cnn w8-flatten | 9,098 | 98.12 ± 0.16 | 98.45 ± 0.09 |

CNN dùng ít tham số hơn MLP khoảng 5.6 lần nhưng có `val_acc` cao hơn 2.86 điểm phần trăm.

- **Lý do là CNN dùng chung kernel.** Mỗi lớp conv chỉ học một bộ kernel 3×3 và áp nó lên mọi vị trí trong ảnh (unfold + một phép nhân ma trận). Một nét ngang hay một đường cong chỉ cần học một lần, rồi dùng được ở mọi chỗ.
- **MLP phải học riêng từng vị trí.** MLP nối mỗi pixel với mỗi nơ-ron bằng một trọng số riêng, nên cùng một nét ở hai vị trí khác nhau phải học hai lần. Điều này làm tốn tham số và cần nhiều dữ liệu hơn.
- **Đánh đổi:** MLP rất nhanh (p95 0.028 ms, train 1.7 s), còn CNN chậm hơn (p95 0.371 ms, train 21.8 s), vì phép unfold tạo ra nhiều phép nhân hơn trên mỗi ảnh.

## 2. Xáo pixel ở seed 0

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| raw_mlp | 94.90 | 95.28 | +0.38 |
| cnn | 98.22 | 94.50 | −3.72 |

- **MLP gần như không bị ảnh hưởng.** Mức +0.38 nhỏ hơn độ lệch chuẩn giữa các seed (0.37 đến 0.88), nên không có ý nghĩa.
  - MLP duỗi ảnh thành vector 784 số, nên không biết pixel nào nằm cạnh pixel nào.
  - Xáo pixel bằng một hoán vị cố định chỉ đổi thứ tự các đầu vào. MLP vẫn học được trọng số tương ứng, nên không mất thông tin.
- **CNN mất 3.72 điểm.** CNN giả định các pixel gần nhau có liên quan: kernel 3×3 và max-pool đều làm việc trên vùng lân cận.
  - Sau khi xáo, một ô 3×3 chứa các pixel vốn nằm rải rác trên ảnh, nên các nét cục bộ không còn tồn tại.
  - CNN vẫn đạt 94.50% nhờ lớp `flatten → Linear` cuối, nhưng lúc đó nó chỉ còn hoạt động gần giống một MLP nhỏ.
- **Kết luận:** lợi thế của CNN đến từ vị trí tương đối giữa các pixel. Khi vị trí này bị phá, lợi thế cũng mất.

## 3. Thử nghiệm ở seed 0

Ngưỡng `val_acc` = 98.22 − 0.5 = **97.72**.

| Model | Config | val_acc | val_shift4 | params | p95_ms | train_s | Đạt ngưỡng |
|---|---|---:|---:|---:|---:|---:|:---:|
| cnn | w8-flatten (gốc) | 98.22 | 61.52 | 9,098 | 0.393 | 21.4 | ✓ |
| cnn | w8-flatten-aug2 | 98.06 | **90.96** | 9,098 | 0.345 | 23.0 | ✓ |
| cnn | w8-flatten-bn | 98.16 | 63.94 | 9,146 | 0.454 | 23.6 | ✓ |
| cnn | w8-gap | 66.14 | 64.82 | 1,418 | 0.413 | 21.8 | ✗ |
| lstm | default | 96.78 | 46.78 | 24,714 | 0.255 | 7.6 | ✗ |

- **augment 2:** cho model thấy chữ số lệch ±2 pixel ngay lúc train. `val_shift4` tăng 29.4 điểm, `val_acc` chỉ giảm 0.16 điểm, và số tham số, độ trễ gần như giữ nguyên.
- **BatchNorm:** tăng `val_shift4` 2.4 điểm, nhưng mức tăng này nằm trong khoảng dao động giữa các seed của CNN gốc (± 1.54). BatchNorm thêm 48 tham số và làm p95 tăng thêm khoảng 0.06 ms.
- **GAP head:** lấy trung bình bản đồ đặc trưng nên quên vị trí. `val_shift4` gần bằng `val_acc` (64.8 so với 66.1), tức model gần như bất biến với dịch. Đổi lại, head chỉ còn 1,418 tham số và 16 đặc trưng, quá ít để phân biệt 10 chữ số sau 2 epoch, nên accuracy giảm mạnh.
- **LSTM (kiến trúc khác CNN):**
  - LSTM đọc ảnh như một chuỗi 28 hàng, mỗi hàng 28 pixel.
  - Ưu điểm: train nhanh gấp khoảng 2.8 lần (7.6 s so với 21.4 s) và p95 thấp hơn (0.255 so với 0.393 ms).
  - Nhược điểm: dùng nhiều hơn 2.7 lần tham số, kém CNN 1.44 điểm `val_acc` và chịu dịch tệ hơn (46.78 so với 61.52).
  - Lý do: dịch ngang 4 pixel làm thay đổi mọi bước đầu vào của chuỗi, và LSTM không có kernel dùng chung theo chiều ngang như CNN.

## 4. Cấu hình đề xuất

**Model `cnn`, config `w8-flatten-aug2`** (`python train.py --model cnn --augment 2`).

**Lý do chọn:** cấu hình được chọn chỉ dựa trên tập val ở seed 0. Có hai cấu hình đạt ngưỡng 97.72: aug2 và bn. Trong hai cấu hình này, aug2 có `val_shift4` cao nhất (90.96 so với 63.94). Số đo test chỉ dùng để báo cáo, không dùng để chọn.

| Qua 3 seed | val_acc | val_shift4 | test_acc | shift2_acc | shift4_acc | p95_ms | train_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| cnn w8-flatten (gốc) | 98.12 ± 0.16 | 60.35 ± 1.54 | 98.45 ± 0.09 | 95.26 ± 0.72 | 62.95 ± 1.17 | 0.371 | 21.8 |
| cnn w8-flatten-aug2 | 97.94 ± 0.12 | 90.08 ± 0.78 | 98.52 ± 0.06 | 97.71 ± 0.10 | 91.09 ± 0.59 | 0.417 | 24.2 |

So sánh trên cả 3 seed:
- Trên test, cấu hình chọn giữ được accuracy trên ảnh gốc (98.52 so với 98.45, chênh lệch nhỏ hơn độ lệch chuẩn).
- Accuracy khi ảnh dịch 4 pixel tăng từ 62.95 lên 91.09, và khoảng cách này lớn hơn nhiều so với độ lệch chuẩn.
- Model giữ nguyên 9,098 tham số. Chi phí thêm chỉ khoảng 2.4 s train mỗi lượt cho bước augmentation.

**Rủi ro khi dùng thực tế:**
- Model chỉ được train với dịch tối đa ±2 pixel. Ở mức dịch 4 pixel, accuracy vẫn thấp hơn ảnh gốc khoảng 7.4 điểm (91.09 so với 98.52).
- Chữ số thật (ảnh chụp, form viết tay) còn có thể bị lệch xa hơn, xoay, đổi cỡ hoặc dày nét khác MNIST. Augmentation hiện tại không bao phủ các trường hợp này.
- Vì vậy, trước khi dùng cần căn giữa hoặc crop chữ số ở bước tiền xử lý, hoặc mở rộng augmentation, rồi đo lại trên dữ liệu thật.
