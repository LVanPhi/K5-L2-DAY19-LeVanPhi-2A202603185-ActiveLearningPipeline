# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho `baseline`, `round0`, `round1`, `round2`; cấu hình train 50 epoch, `imgsz=640`, `freeze=23`, `batch=8`, `seed=19`).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): **30 ảnh** (từ 3 đoạn ghi `R04`, `R05`, `R06`, mỗi đoạn 10 ảnh), tổng **114 box** gồm `car`: **88**, `truck`: **13**, `pedestrian`: **13**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `python tools/al.py init --seed 42` để chọn ngẫu nhiên có phân tầng trải đều trên cả 7 đoạn ghi trong pool (`R01`, `R02`, `R03`, `R07`, `R08`, `R09`: mỗi đoạn 3 ảnh; `R10`: 2 ảnh), đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train ban đầu phủ đa dạng bối cảnh đường phố và ánh sáng thay vì lặp lại các khung hình gần giống nhau (tổng 49 box: `car: 40`, `truck: 5`, `pedestrian: 4`).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): Áp dụng nhất quán [docs/GUIDELINE.md](docs/GUIDELINE.md) cho cả test và các vòng train, đồng thời giữ thống nhất cho các ca ranh giới:
  - Rơ-moóc khung lưới che xe kéo (`d19_007.jpg`, `d19_047.jpg`, `d19_157.jpg`, `d19_167.jpg`, `d19_230.jpg`, `d19_264.jpg`) và rơ-moóc được pickup kéo (`d19_037.jpg`, `d19_220.jpg`): không gán rơ-moóc.
  - Xe buýt/shuttle cỡ lớn (`d19_084.jpg`, `d19_156.jpg`, `d19_184.jpg`, `d19_093.jpg`) và người đang đạp xe (`d19_253.jpg`): bỏ hẳn.
  - Xe bán tải lắp thùng dụng cụ/thùng kín chuyên dụng cao hơn cabin (`d19_070.jpg`, `d19_133.jpg`) và xe RV/camper cỡ lớn (`d19_272.jpg`): gán `truck`.
  - Ảnh không có vật nào đạt ngưỡng cao ≥ 16 px (`d19_267.jpg` ở test; `d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg`, `d19_278.jpg` ở vòng 0): duyệt với 0 box.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.649 | 0.827 | 0.711 | 0.764 | 0.828 | 0.305 | 0.815 |
| round0 | 20 | 0.662 | 0.875 | 0.737 | 0.800 | 0.880 | 0.406 | 0.702 |
| round1 | 35 | 0.717 | 0.879 | 0.763 | 0.817 | 0.885 | 0.464 | 0.800 |
| round2 | 50 | 0.758 | 0.793 | 0.807 | 0.800 | 0.883 | 0.538 | 0.855 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 48 / 7 / 1 / 12 / 9 | `d19_288.jpg` (`uncertainty = 0,8600`): ngược sáng mạnh, nhiều xe đỗ chồng nhau bên trái kèm xe tải trắng bị khuất một phần. `d19_230.jpg` (`uncertainty = 0,8223`): model phân vân gán cả `car` và `truck` lên rơ-moóc khung lưới giữa đường. |
| round2 | 15 / 15 | 43 / 1 / 1 / 12 / 3 | `d19_088.jpg` (`uncertainty = 0,7960`): ngã tư nhiều xe dàn ngang, có người đi bộ đứng sát cột đèn và xe tải xa phía phải. `d19_093.jpg` (`uncertainty = 0,6796`): nhiều xe nối đuôi kèm xe buýt khớp nối và minivan mép trái bị gán trùng `truck`. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): Sau 3 vòng train (50 ảnh), `mAP50` tăng liên tục từ `0,649` (baseline) → `0,662` (`round0`) → `0,717` (`round1`) → `0,758` (`round2`), tổng mức tăng **+0,109**. Cả ba lớp đều vượt baseline ở `round2`: `car` tăng từ `0,828 → 0,883` (+0,055), `truck` tăng từ `0,305 → 0,538` (+0,233), và `pedestrian` tăng từ `0,815 → 0,855` (+0,040). Riêng `pedestrian` ở `round0` giảm tạm thời (`0,815 → 0,702`) vì 20 ảnh ban đầu chỉ có 4 box người; sau khi bổ sung thêm 5 box ở `round1` và 3 box ở `round2`, AP50 phục hồi lên `0,800` và đạt `0,855`. Recall tổng tăng đều qua mọi vòng (`0,711 → 0,737 → 0,763 → 0,807`).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (+0,233 AP50, từ `0,305` lên `0,538`). Lý do: trọng số COCO gốc lệch định nghĩa với guideline bài lab (thường nhầm xe buýt/pickup hoặc bỏ sót van giao hàng/xe tải thùng nhỏ), nên khi được fine-tune và bổ sung thêm nhiều mẫu `truck` ở `round1` (+6 box) và `round2` (+8 box), AP50 tăng mạnh nhất.
  - **Kém nhất:** vẫn là `truck` (`AP50 = 0,538`, Recall `0,385`, Precision `0,455` ở `round2`, thấp hơn nhiều so với `car: 0,883` và `pedestrian: 0,855`). Lý do: tổng số mẫu `truck` trong 50 ảnh train vẫn còn ít (19 box so với 143 box `car`), đồng thời ngoại hình van giao hàng thân kín hoặc pickup lắp thùng chuyên dụng rất gần `car` nên model dễ phân loại nhầm.
- **Lỗi theo ID ảnh** (ở `round2`, ngưỡng `conf >= 0,25`, `IoU = 0,50`):
  - **Ví dụ bỏ sót (FN):** `d19_024.jpg` — bỏ sót `pedestrian` ở mép trái `(5, 154, 16, 175)` (cao 21 px) và `d19_084.jpg` — bỏ sót `pedestrian` `(399, 139, 408, 156)` (cao 17 px, đứng sát sau người khác). *Giả thuyết:* đối tượng có chiều cao sát ngưỡng 16 px, độ tương phản thấp trong bóng tối hoặc bị che khuất một phần, trong khi toàn bộ tập train 50 ảnh chỉ có 12 box `pedestrian`.
  - **Ví dụ nhận nhầm (FP):** `d19_024.jpg` — hai xe van giao hàng thân kín (`truck` trong nhãn test) bị dự đoán nhầm thành `car` với độ tin cậy cao (`conf = 0,710` tại `(39, 145, 84, 173)`, IoU = 0,96 với GT `truck`; `conf = 0,816` tại `(81, 146, 115, 172)`, IoU = 0,83); tương tự ở `d19_070.jpg`, xe dịch vụ lắp thùng dụng cụ `(325, 123, 480, 196)` bị nhận nhầm thành `car` (`conf = 0,355`, IoU = 0,97 với GT `truck`). *Giả thuyết:* phần đầu xe van giao hàng/xe dịch vụ rất giống `car`, mà lớp `car` chiếm tỷ trọng áp đảo (143/174 box train) và trọng số COCO gốc vốn thiên về gán van/pickup là `car`.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?** Vòng 0 lấy mẫu đều theo đoạn ghi nên chứa cả 4 ảnh trống/xe quá xa không có box nào (`d19_039.jpg`, `d19_155.jpg`, `d19_195.jpg`, `d19_278.jpg`), mật độ trung bình 2,45 box/ảnh. Ngược lại, các ảnh model chọn ở `round1` (trung bình 4,53 box/ảnh) và `round2` (3,80 box/ảnh) không có ảnh rỗng mà tập trung mạnh vào các cảnh khó: đông xe đỗ chồng nhau, ngược sáng/bóng râm (`d19_288.jpg`, `d19_177.jpg`), có rơ-moóc khung lưới dễ nhận nhầm (`d19_157.jpg`, `d19_167.jpg`, `d19_230.jpg`), xe buýt (`d19_093.jpg`), và nhiều xe tải/van bị bỏ sót (`d19_133.jpg`, `d19_129.jpg`).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào?** Cỡ mẫu test nhỏ, đặc biệt `truck` và `pedestrian` mỗi lớp chỉ có **13 box** — chỉ cần thay đổi đúng/sai 1–2 box là Recall đã nhảy ~8–15%, nên biến động AP50 giữa các vòng có thể chịu nhiễu thống kê lớn. Ngoài ra, 30 ảnh chỉ đến từ 3 đoạn ghi (`R04`, `R05`, `R06`) cùng điều kiện ban ngày, nên điểm cao trên bộ test này chưa đảm bảo model tổng quát tốt sang điều kiện ban đêm, trời mưa, góc camera khác hoặc mật độ người đi bộ dày hơn.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?** Tôi dừng ở **`round2`** (tổng 50 ảnh train) vì đã hoàn thành đủ 2 vòng active learning theo yêu cầu, `mAP50` cải thiện rõ và ổn định lên `0,758`. Nếu có thêm hai giờ, tôi sẽ: (1) soát nhãn và train tiếp `round3` (15 ảnh model đã gợi ý sẵn trong `selections/round3.txt`) để bổ sung thêm mẫu `truck` (đặc biệt van giao hàng thân kín và xe tải dịch vụ) cùng `pedestrian` nhỏ trong bóng râm; (2) phân tích nguyên nhân Precision ở ngưỡng `0,25` giảm từ `0,879` (`round1`) xuống `0,793` (`round2`) và kiểm tra đường cong Precision–Recall để chọn ngưỡng tin cậy phù hợp hơn khi triển khai.
