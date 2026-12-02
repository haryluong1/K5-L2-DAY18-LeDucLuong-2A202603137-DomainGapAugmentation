# Báo cáo Day 18

Mã số: 2A202603137
Link fork GitHub: https://github.com/haryluong1/K5-L2-DAY18-LeDucLuong-2A202603137-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab · GPU T4 (device 0)

## 1. Dữ liệu và rà nhãn

Sau khi rà thủ công toàn bộ 24 ảnh tập `test_real` và 30 ảnh tập `real_train` rồi chạy `python scripts/lab.py labels`, thống kê so với nhãn gán sẵn của YOLO26x như sau:

- Tập `test_real` (24 ảnh, lưu tại `results/test_labels.xml`): thu được **103 `car`, 21 `person`** · so với gán sẵn: **giữ nguyên 124, chỉnh 0, thêm 0, xóa 19**.
- Tập `real_train` (30 ảnh, lưu tại `results/train_labels.xml`): thu được **133 `car`, 11 `person`** · so với gán sẵn: **giữ nguyên 143, chỉnh 1, thêm 0, xóa 33**.

Khi rà nhãn, các lỗi phổ biến nhất của mô hình gán sẵn YOLO26x gồm: (1) liên tục nhận nhầm phần **nắp capo của chính xe gắn camera** ở mép dưới ảnh (`y ≈ 268–300`) thành 1–2 box `car` chồng lên nhau, điển hình trên `r045.jpg`, `r047.jpg`, `r050.jpg`, `r054.jpg`, `r066.jpg` và `r030.jpg`; (2) gán nhầm **người đang điều khiển xe đạp/xe máy** thành `person` trái với quy tắc bài lab (ví dụ `r011.jpg`, `r029.jpg`, `r031.jpg`); (3) sinh các box thừa chồng lấp hoặc quá nhỏ ở nền xa (`r024.jpg`, `r048.jpg`, `r064.jpg`, `r069.jpg`); và (4) cắt thiếu phần đầu người đi bộ trên `r058.jpg`, cần kéo mở rộng cạnh trên từ `y = 144` lên `y = 124`.

Trường hợp khó quyết định nhất là các vật thể nằm đúng **ranh giới ngưỡng kích thước 12×12 pixel** (144 px²) hoặc bị che khuất phần lớn thân xe ở làn xa trong bóng râm, chẳng hạn các vật thể nhỏ trên `r011.jpg`, `r018.jpg` và dãy xe đậu xa trên `r024.jpg`, `r048.jpg`. Với các trường hợp này, tôi áp dụng nhất quán quy tắc loại bỏ vật có diện tích dưới 144 px² và chỉ giữ những xe/người nhìn rõ hình dạng phần không bị che, sau đó kiểm tra lại toàn bộ qua hai ảnh tổng hợp `results/test_labels.jpg` và `results/train_labels.jpg`.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 64.2

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 41.5 | 61.9 | 21.1 | 70.3 |
| synth_only | 31.3 | 38.6 | 24.0 | 95.5 |

Mô hình `synth_only` (train trên toàn bộ 448 ảnh CARLA) đạt rất cao trên tập mô phỏng (`AP50 synth = 95.5`) nhưng sụt mạnh xuống chỉ còn `31.3` trên ảnh đường thật (`Recall` chỉ `25.8%`), tạo ra **domain gap lên tới 64.2 điểm AP50**. Trong khi đó `real_only` chỉ dùng 30 ảnh thật đạt `41.5` AP50 thật nhưng điểm `person` rất thấp (`21.1`) do tập `real_train` chỉ có vỏn vẹn 11 nhãn `person`.

Quan sát `results/synth_only_misses.jpg`, trên ảnh `r028.jpg` mô hình `synth_only` bỏ sót gần như toàn bộ xe ô tô và người đi bộ (kể cả chiếc bán tải trắng rất lớn ở cận cảnh bên phải và hàng xe/người nằm dưới bóng râm tán cây). Tương tự trên `r015.jpg` và `r020.jpg`, mô hình bỏ sót cả xe bán tải chạy phía trước, xe bị cắt một phần ở mép khung hình và toàn bộ dãy xe/người kích thước nhỏ phía xa. Nguyên nhân đến từ khác biệt lớn giữa hai miền dữ liệu: ảnh thật từ camera hành trình có độ tương phản ngược sáng mạnh (bầu trời chói, mặt đường và bóng cây rất tối), nhiều xe đậu sát chồng lấp và vật thể ở xa rất nhỏ; ngược lại ảnh mô phỏng CARLA có ánh sáng nhân tạo phẳng, 50% là ảnh ban đêm/mưa/sương mù, bề mặt vật liệu mượt kiểu đồ họa và bối cảnh đường phố thưa thớt hơn nhiều.

## 3. Quá trình thử nghiệm

Tôi triển khai 7 lượt thử nghiệm liên tiếp (`thu1` → `thu7`, giữ nguyên `scripts/augment.py` gốc) theo nguyên tắc thay đổi có kiểm soát từ trộn dữ liệu, lọc miền synthetic, augmentation đơn giản, nâng cao (online và offline) đến tinh chỉnh độ phân giải và đóng băng backbone:

1. **`thu1` (trộn 30 ảnh thật + 200 ảnh synth chưa lọc, không aug, 400 bước, `imgsz=480`, `freeze=10`):**
   - *Giả thuyết:* Bổ sung 200 ảnh synthetic (100% có `person`) sẽ khắc phục tình trạng thiếu mẫu `person` của `real_only` và nâng AP50 trên ảnh thật.
   - *Kết quả:* AP50 thật tăng mạnh từ `41.5` lên **`51.9`** (+10.4), trong đó `car` tăng `61.9 → 68.1` và `person` nhảy vọt `21.1 → 35.8` (+14.7), Precision tăng lên `76.1`. Xem `results/thu1_misses.jpg`, các xe lớn ở gần trên `r028.jpg` và `r015.jpg` đã được phát hiện tốt, lỗi bỏ sót còn lại chủ yếu là vật nhỏ ở xa.
   - *Quyết định:* Giảm tỷ lệ ảnh synth nhiễu (đêm/mưa/sương) và tăng trọng số ảnh thật ở lượt sau.

2. **`thu2` (lặp ảnh thật x2 = 60 + lọc 100 ảnh synth ban ngày trời quang `night=0, rain=0, fog=0`, không aug, 400 bước):**
   - *Giả thuyết:* Tập `test_real` đều là ban ngày trời quang, nên lọc đúng 100 ảnh synth `day_clear` và lặp ảnh thật x2 sẽ giảm domain gap tốt hơn 200 ảnh chưa lọc.
   - *Kết quả:* AP50 thật lại giảm xuống **`47.8`** (`car = 65.4`, `person = 30.2`, Recall tụt còn `50.8`).
   - *Phân tích & quyết định:* Soi ảnh batch thực tế (`results/thu3_batch.jpg`, ví dụ `m012.jpg` và `train-s-03-0043.jpg`) phát hiện tập con `day_clear` trong CARLA chứa rất nhiều khung hình chỉ có 1 chiếc xe buýt lớn đứng cùng 1 người và hoàn toàn không có `car` (`n_car = 0`), làm giảm mạnh độ đa dạng mẫu xe và bối cảnh. Trước khi đổi lại bộ lọc synth, tôi giữ nguyên nền dữ liệu của `thu2` để đo riêng tác động của augmentation đơn giản.

3. **`thu3` (nền `thu2` + chỉ bật augmentation đơn giản `fliplr=0.5`, `hsv_h=0.015`, `hsv_s=0.4`, `hsv_v=0.4`, `translate=0.1`, `scale=0.4`, 400 bước):**
   - *Giả thuyết:* Lật ngang, đổi độ sáng/màu HSV và thu phóng sẽ giúp mô hình thích nghi tốt hơn với bóng râm ngược sáng và kích thước vật đa dạng.
   - *Kết quả:* AP50 thật nhảy vọt từ `47.8` lên **`54.2`** (+6.4 so với `thu2`, +12.7 so với `real_only`), riêng `person` tăng vọt lên **`40.6`**, Recall đạt `58.1%`, Precision giữ cao `75.8%`. Quan sát `results/thu3_batch.jpg` cho thấy ảnh sau biến đổi sắc nét, màu tự nhiên và khung nhãn ôm sát vật thể không bị lệch.
   - *Quyết định:* Giữ bộ augmentation đơn giản này và thử bổ sung augmentation nâng cao online (`mosaic`, `mixup`) để trị lỗi bỏ sót vật nhỏ trên `results/thu3_misses.jpg`.

4. **`thu4` (từ `thu3`, bật thêm `mosaic=0.8`, `mixup=0.1` và tăng lên 600 bước):**
   - *Giả thuyết:* Ghép 4 ảnh bằng `mosaic` và trộn ảnh `mixup` sẽ tạo nhiều vật thể nhỏ và chồng lấp hơn.
   - *Kết quả:* Recall tăng lên `61.3%` nhưng AP50 thật giảm còn **`51.8`** (`person` tụt về `35.4`, Precision giảm xuống `70.4`).
   - *Phân tích từ ảnh:* Kiểm tra `results/thu4_batch.jpg` (ô `r069.jpg` góc dưới trái) thấy `mixup` trộn mờ một chiếc xe buýt CARLA đè lên hàng xe thật trên đường, tạo ra các đối tượng mờ bóng chồng lấp gây nhiễu cho mô hình và làm giảm độ chính xác trên người đi bộ kích thước nhỏ.
   - *Quyết định:* Bỏ `mixup`, thử chuyển sang hướng augmentation nâng cao offline để thu hẹp khoảng cách màu sắc và bổ sung vật nhỏ.

5. **`thu5` (90 thật + 100 synth `day_clear` + 100 ảnh offline aug trên synth: `copies=1`, `apply_to="synth"`, `style="hist"`, `paste_car=4`, `paste_person=2`, `blur=0.5`, `jpeg=20`, kết hợp `mosaic=0.7`, 600 bước):**
   - *Giả thuyết:* Áp phân bố màu từ ảnh thật (`hist`) và dán thêm `car`/`person` cỡ nhỏ lên ảnh synth sẽ vừa giảm lệch màu vừa tăng mật độ vật nhỏ.
   - *Kết quả:* `car` tăng lên `69.4` nhưng `person` giảm về `34.5`, AP50 thật đạt **`52.0`** (thấp hơn `thu3`).
   - *Phân tích từ ảnh:* Soát `results/thu5_augmented.jpg` thấy rõ nguyên nhân: khớp lược đồ màu `style="hist"` gây **lệch/cháy màu nặng** ở bầu trời và mặt đường (ảnh giữa-phải chuyển sang nền xanh neon và bóng đen gắt), đồng thời một số xe dán thêm (`paste_car`) chồng đè thiếu tự nhiên lên thân xe buýt CARLA ở ảnh trên-phải.
   - *Quyết định:* Bỏ `hist` và `mixup`, quay lại nền `thu3` sạch hơn để giải quyết đúng hai nút thắt cốt lõi đã phát hiện: độ phân giải cho vật nhỏ (`imgsz=640`) và thiếu mẫu `car` trong tập synth (`min_car=1`).

6. **`thu6` (90 thật `real=3` + 200 ảnh synth lọc `min_car=1`, giữ augmentation đơn giản của `thu3`, nâng `imgsz=640`, 800 bước, `freeze=10`):**
   - *Giả thuyết:* Lọc 200 ảnh synth đều có ít nhất 1 `car` (và đều có sẵn `person`) loại bỏ các cảnh xe buýt trống, kết hợp tăng `imgsz` từ `480` lên `640` và tăng 800 bước sẽ cải thiện mạnh khả năng bắt cả `car` lẫn `person` kích thước nhỏ ở xa.
   - *Kết quả:* AP50 thật bứt phá lên **`62.6`** (+21.1 so với `real_only`, +8.4 so với `thu3`): `car` đạt **`76.8`**, `person` đạt **`48.4`**, Recall tăng vọt lên **`67.7%`** và Precision duy trì **`75.7%`**. Quan sát `results/thu6_batch.jpg` cho thấy mọi ảnh synth trong batch (`train-s-02-0032.jpg`, `train-s-03-0027.jpg`, `m092.jpg`) đều có đủ cả `car` và `person` với box chính xác, màu sắc tự nhiên; trên `results/thu6_misses.jpg`, phần lớn dãy xe nhỏ ngang giao lộ ở `r020.jpg` và người đi bộ qua đường đã được bắt trúng.
   - *Quyết định:* Kiểm chứng xem mở khóa toàn bộ backbone (`freeze=0`) kết hợp `mosaic` nhẹ có giúp tăng thêm không.

7. **`thu7` (từ `thu6`, mở khóa toàn bộ backbone `freeze=0`, thêm `mosaic=0.5`, 1000 bước):**
   - *Giả thuyết:* Cho phép cập nhật cả 10 tầng backbone đầu cùng `mosaic=0.5` và 1000 bước có thể học đặc trưng vật nhỏ sâu hơn.
   - *Kết quả:* AP50 thật giảm xuống **`58.1`** (`car = 70.9`, `person = 45.2`, Recall `61.3%`, Precision `72.4%`).
   - *Phân tích & quyết định:* Khi tập ảnh thật chỉ có 30 ảnh gốc còn 200 ảnh là đồ họa CARLA, việc mở khóa toàn bộ backbone (`freeze=0`) làm mô hình dễ dịch chuyển đặc trưng nền tảng sang miền synthetic và đánh mất biểu diễn tổng quát học từ ảnh tự nhiên (pretrained COCO). Do đó giữ `freeze=10` như ở `thu6` là lựa chọn tốt và ổn định hơn.

## 4. Kết quả và kết luận

Bảng tổng hợp từ `python scripts/lab.py compare`:

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 41.5 | 61.9 | 21.1 | 53.2 | 70.2 | 70.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 31.3 | 38.6 | 24.0 | 25.8 | 76.2 | 95.5 |
| thu6 | 90+200+0 | 800 | 640 | 10 | 62.6 | 76.8 | 48.4 | 67.7 | 75.7 | 100.0 |
| thu7 | 90+200+0 | 1000 | 640 | 0 | 58.1 | 70.9 | 45.2 | 61.3 | 72.4 | 99.7 |
| thu3 | 60+100+0 | 400 | 480 | 10 | 54.2 | 67.9 | 40.6 | 58.1 | 75.8 | 99.8 |
| thu5 | 90+100+100 | 600 | 480 | 10 | 52.0 | 69.4 | 34.5 | 57.3 | 70.3 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 51.9 | 68.1 | 35.8 | 54.0 | 76.1 | 99.8 |
| thu4 | 60+100+0 | 600 | 480 | 10 | 51.8 | 68.2 | 35.4 | 61.3 | 70.4 | 99.8 |
| thu2 | 60+100+0 | 400 | 480 | 10 | 47.8 | 65.4 | 30.2 | 50.8 | 75.9 | 100.0 |

Cấu hình được chọn là **`thu6`** (`real=3`, `synth={"count": 200, "min_car": 1}`, augmentation đơn giản `fliplr/hsv/translate/scale`, `iterations=800`, `imgsz=640`, `freeze=10`). So với baseline `real_only`, **`thu6` tăng +21.1 điểm AP50 trên ảnh thật** (`62.6` so với `41.5`), cải thiện đồng đều cả hai lớp (`car` tăng `+14.9` từ `61.9` lên `76.8`; `person` tăng `+27.3` từ `21.1` lên `48.4`), đồng thời nâng Recall từ `53.2%` lên `67.7%` và Precision từ `70.2%` lên `75.7%`. Thực nghiệm cho thấy bốn yếu tố quyết định nhất là: bổ sung đủ ảnh synthetic có cả hai lớp (`min_car=1`) để bù thiếu mẫu `person`, dùng augmentation hình học và ánh sáng vừa phải thay vì các phép làm biến dạng mạnh (`mixup`, `hist`), nâng độ phân giải đầu vào lên `640` để giữ chi tiết vật thể nhỏ ở xa, và giữ `freeze=10` để bảo toàn đặc trưng ảnh thật của backbone.

Tuy nhiên, kết luận này có giới hạn quan trọng về mặt bằng chứng: toàn bộ 7 lượt thử nghiệm đều được so sánh và chọn cấu hình trên cùng một tập `test_real` rất nhỏ gồm **24 ảnh** (chỉ có 103 `car` và 21 `person`, nên chênh lệch đúng/sai chỉ 1–2 người đi bộ đã làm AP50 dao động đáng kể). Việc lặp lại nhiều quyết định tối ưu trên cùng một tập đánh giá nhỏ có thể dẫn tới hiện tượng chọn cấu hình ăn khớp ngẫu nhiên với đặc trưng riêng của 24 ảnh này (validation overfitting), ngoài ra mọi lượt đều chạy cố định ở `seed=0` nên chưa đo phương sai giữa nhiều seed lấy mẫu synthetic khác nhau. Vì vậy hiệu năng thực tế của `thu6` cần được kiểm chứng độc lập trên tập chấm riêng chưa từng thấy của Coach.
