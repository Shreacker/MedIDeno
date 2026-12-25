# Stage 1B — Đề xuất micro-adjustment cho grader

## Baseline hiện tại

- Run: `results/Grader.local_ep25_bs4`
- Checkpoint tốt nhất: `results/Grader.local_ep25_bs4/weights/Grader.local_ep25_bs4_best.pt`
- Epoch tốt nhất: 24/25
- Candidate cache: `results/Grader/candidates_4de8b0a231` (2.038 lát, khoảng 10,65 GB)
- Kết quả test:
  - `mean_hard_acc = 0.9226`
  - `mean_all_acc = 0.9422`
  - `mean_hard_spearman = 0.9335`
  - `mean_mae = 0.0260`
- Độ lệch tuyệt đối theo head trên test:
  - m_SSIM: 0.0416
  - m_GMSD: 0.0152
  - m_FSIM: 0.0224
  - m_LPIPS: 0.0250
- Thời gian train khoảng 50 giây/epoch; VRAM ổn định khoảng 1,19 GB.

## Chẩn đoán nhanh

### 1. Phần lớn lỗi ranking nằm ở các cặp gần hòa

Khi loại các cặp có điểm thật chênh dưới ngưỡng nhất định, hard accuracy tăng mạnh:

| Head | Mọi cặp | Loại cặp `<=0.01` | Loại cặp `<=0.02` |
|---|---:|---:|---:|
| m_SSIM | 0.9489 | 0.9869 | 0.9974 |
| m_GMSD | 0.8929 | 0.9971 | 1.0000 |
| m_FSIM | 0.9222 | 0.9613 | 0.9776 |
| m_LPIPS | 0.9265 | 0.9618 | 0.9739 |

Độ lệch chuẩn trung bình giữa các candidate trong cùng một lát:

- m_SSIM: 0.0614
- m_GMSD: 0.0186
- m_FSIM: 0.0307
- m_LPIPS: 0.0412

m_GMSD nén trong khoảng hẹp nên đặc biệt dễ bị near-tie chi phối metric tổng.

### 2. Ranking loss đang chiếm phần lớn giá trị loss

Ở epoch 24:

- `val_huber ≈ 0.0024`
- `val_rank ≈ 0.0188`
- `val_loss ≈ 0.0211`

Ranking loss hiện chiếm khoảng 89% giá trị loss. Giá trị loss không phản ánh trực tiếp tỉ lệ gradient, nhưng cho thấy cấu hình hiện tại ưu tiên ranking rất mạnh so với regress điểm tuyệt đối.

### 3. Model có bias âm rõ ở các chuỗi không dùng denoiser

Bias trung bình `pred - true` trên test, tập trung ở nhóm yếu:

| Candidate | m_SSIM | m_GMSD | m_FSIM | m_LPIPS |
|---|---:|---:|---:|---:|
| `00_low_dose` | -0.0884 | -0.0389 | -0.0668 | -0.0601 |
| `04_usgf_mild` | -0.0772 | -0.0295 | -0.0580 | -0.0484 |
| `03_usgf_strong` | -0.0688 | -0.0308 | -0.0459 | -0.0250 |
| `02_base_denoiser` | -0.0570 | -0.0186 | -0.0261 | -0.0071 |

Ngược lại, các chuỗi có denoiser kèm JBF/USGF thường có bias gần 0.

### 4. Đầu ra bị nén về phía trung bình

Affine fit oracle trên test cho hệ số:

| Head | a | b | MAE trước | MAE sau oracle |
|---|---:|---:|---:|---:|
| m_SSIM | 0.919 | 0.0760 | 0.0416 | 0.0319 |
| m_GMSD | 0.779 | 0.2152 | 0.0152 | 0.0063 |
| m_FSIM | 0.771 | 0.2087 | 0.0224 | 0.0136 |
| m_LPIPS | 0.840 | 0.1486 | 0.0250 | 0.0228 |

Đây chỉ là trần kỳ vọng nếu calibration chuyển giao tốt từ validation sang test, không phải kết quả calibration đã áp dụng.

## Thứ tự ưu tiên đề xuất

| Ưu tiên | Hạng mục | Chi phí | Tác động kỳ vọng | Trạng thái bằng chứng |
|---:|---|---|---|---|
| 1 | Calibration tuyến tính theo từng head, fit trên validation | Rất thấp | Giảm MAE/calibration error | Đã đo oracle trên test |
| 2 | Giảm `lambda_rank` và thêm margin cho ranking loss | Khoảng 22 phút/lần retrain | Cải thiện hard accuracy/spearman trên val | Suy luận từ loss và near-tie |
| 3 | Warmup ranking loss | Gộp với ưu tiên 2 | Ổn định giai đoạn đầu | Chưa ablation |
| 4 | Tăng trọng số loss cho candidate yếu | Khoảng 22 phút/lần retrain | Giảm bias ở nhóm không dùng denoiser | Đã đo bias trên test |
| 5 | Tăng train crop từ 256 lên 320 hoặc tách riêng train crop | Khoảng 22–40 phút/lần retrain | Giảm lệch train/eval về kích thước ngữ cảnh | Giả thuyết cần ablation |
| 6 | EMA hoặc ensemble nhiều seed | Trung bình | Ổn định dự đoán, giảm phương sai | Chưa ablation |

## 1. Calibration sau train

### Cách làm

Với mỗi head, fit:

```text
pred_cal = clip(a * pred + b, 0, 1)
```

Quy trình không làm leak test:

1. Dùng checkpoint best hiện tại để sinh prediction cho toàn bộ validation.
2. Có thể kiểm chứng chuyển giao bằng cách chia validation theo bệnh nhân: fit trên một phần, đánh giá trên phần còn lại.
3. Nếu calibration có lợi, refit trên toàn bộ validation.
4. Lưu `a`, `b` cho từng head vào một file JSON cạnh checkpoint hoặc trong chính checkpoint.
5. Chỉ sau khi đóng băng calibration mới chạy test cuối.

### Kỳ vọng

- Cải thiện MAE và mức độ phù hợp của điểm tuyệt đối.
- Hữu ích nếu grader được dùng làm reward tuyệt đối ở Stage 2.
- Affine với `a > 0` là đơn điệu theo từng head nên không tự nó làm thay đổi thứ tự của các candidate trong cùng một head và cùng một lát, trừ trường hợp bị clip ở biên 0/1.
- Vì vậy calibration không nên được kỳ vọng trực tiếp làm tăng pairwise hard accuracy.

### Điều kiện dừng

Chỉ giữ calibration nếu MAE validation held-out giảm so với không calibration. Nếu hệ số fit ra `a <= 0`, bất thường lớn hoặc calibration làm MAE tệ đi, giữ identity mapping `a=1, b=0`.

## 2. Ablation ranking loss: `lambda_rank` và margin

### Bối cảnh

`lambda_rank` đã nằm trong `loss_config.lambda_rank` ở `config/Grader.local.conf`, nên có thể ablation mà không cần sửa code. Margin hiện chưa có trong `IQARankingLoss`.

Công thức hiện tại chỉ phạt các cặp có `d_gt > 1e-6`, kể cả cặp chênh nhau cực nhỏ. Với margin `m`, chỉ phạt:

```text
abs(d_gt) > m
```

### Ma trận ablation đề xuất

| Run | `lambda_rank` | Margin | Mục đích |
|---|---:|---:|---|
| R0 | 1.0 | 0.0 | Baseline hiện tại |
| R1 | 0.5 | 0.0 | Kiểm tra giảm trọng số ranking thuần túy |
| R2 | 1.0 | 0.01 | Kiểm tra loại near-tie |
| R3 | 0.5 | 0.01 | Kết hợp hai thay đổi có khả năng tốt nhất |
| R4 | 0.3 | 0.005 | Phương án dự phòng nếu R1/R3 chưa đủ |

Không cần chạy cả năm biến thể ngay. Thứ tự hợp lý:

1. R3 — kết hợp.
2. R1 — nếu R3 không tốt, xác định margin hay lambda gây vấn đề.
3. R2 — nếu cần tách riêng tác động của margin.

### Warmup ranking loss

Có thể nhân `lambda_rank` theo epoch:

```text
rank_multiplier = 0 trong epoch đầu
rồi tăng dần về 1 trong vài epoch tiếp theo
```

Ví dụ: bắt đầu tăng từ epoch 3 và đạt mức đầy đủ ở epoch 8. Đây là thay đổi phụ sau R1/R3, không nên thêm đồng thời vào cùng một ablation đầu tiên nếu muốn biết nguyên nhân cải thiện hoặc suy giảm.

### Lệnh retrain mẫu

Candidate cache được tái sử dụng vì loss không nằm trong candidate key:

```powershell
uv run python grader.py --config .\config\Grader.local.conf --no-amp --num_workers 2 --comment rank05_margin001
```

Mỗi run nên dùng `--comment` riêng để không ghi đè baseline.

### Tiêu chí chọn

Ưu tiên theo validation, không chọn bằng test:

1. `val_mean_hard_acc` cao hơn baseline `0.9249` ít nhất khoảng `0.003`.
2. `val_mean_mae` không tệ hơn baseline quá khoảng 5%.
3. `val_mean_hard_spearman` không giảm đáng kể.
4. Kiểm tra riêng FSIM và LPIPS vì đây là hai head yếu nhất.

## 3. Tăng trọng số cho nhóm candidate yếu

### Cách làm khả thi

Dataset hiện tải cả 15 candidate trong một lát, nên không thể oversample riêng một candidate bằng sampler thông thường. Cách phù hợp là thêm trọng số candidate vào loss:

- Nhân Huber loss của `00_low_dose`, `03_usgf_strong`, `04_usgf_mild` khoảng 1.5 lần.
- Với ranking loss, trọng số một cặp có thể dùng trung bình hoặc trung bình hình học của trọng số hai candidate.
- Chạy một ablation riêng với cấu hình ranking tốt nhất ở mục 2.

### Rủi ro

Tăng trọng số có thể làm model tốt hơn ở nhóm yếu nhưng tệ hơn ở các chuỗi có denoiser vốn quan trọng hơn cho Stage 2. Vì vậy nên giữ hệ số vừa phải và đánh giá theo từng candidate, không chỉ theo metric tổng.

### Phương án thay thế

Oversample theo lát có lỗi cao ở các candidate yếu. Cách này phức tạp hơn vì cần sinh prediction trên train bằng checkpoint hiện tại, tính điểm lỗi theo lát rồi đưa vào sampler. Chỉ nên làm nếu candidate weighting cho thấy tín hiệu tốt nhưng chưa đủ.

## 4. Train crop lớn hơn hoặc tách train crop khỏi build crop

Hiện `crop_size=256` được dùng cho cả lúc build bbox candidate và lúc cắt crop khi train. Nếu đổi trực tiếp `crop_size` lên 320/384, candidate key sẽ thay đổi và có thể kích hoạt build lại cache không cần thiết.

Cách triển khai tốt hơn:

1. Giữ thông số build/bbox hiện tại để tái sử dụng candidate cache.
2. Thêm `train_crop_size` riêng, ví dụ 320.
3. Truyền `train_crop_size` vào IQA train loader.
4. Khi bbox nhỏ hơn train crop, giữ nguyên ảnh như cơ chế hiện tại rồi pad theo batch.

### Lựa chọn

- Thử `train_crop_size=320` trước.
- Chỉ thử 384 nếu 320 cho tín hiệu tốt.
- Có thể giảm jitter hiện tại từ ±32 px xuống khoảng ±16 px trong cùng một ablation, nhưng nên tách biến để biết tác động.

## 5. EMA hoặc ensemble

### EMA

Thêm exponential moving average cho trọng số model và đánh giá EMA ở mỗi epoch. Val loss hiện còn dao động giữa các epoch, nên EMA là ứng viên hợp lý để ổn định lựa chọn checkpoint.

### Ensemble

Train thêm hai seed với cấu hình tốt nhất và trung bình prediction của ba model. Cách này thường giảm MAE và phương sai dự đoán, nhưng:

- Tăng gấp ba chi phí inference của grader ở Stage 2.
- Tăng độ phức tạp đóng gói.
- Chỉ nên làm sau khi đã chốt cấu hình loss/crop tốt nhất.

## Những việc không nên ưu tiên

### Flip TTA lúc inference

Đã kiểm tra nhanh trên một batch test: MAE gần như không đổi và accuracy giảm nhẹ. Bằng chứng hiện chưa đủ mạnh để loại trừ hoàn toàn, nhưng không đáng ưu tiên trước ranking/calibration. Nếu muốn kết luận chắc chắn, cần đo trên toàn bộ validation bằng đúng checkpoint và đúng pipeline eval.

### Đổi input sang `[-1, 1]` mà không retrain

Model hiện tại đã được train với ảnh trong `[0, 1]`. Kiểm tra zero-shot trên một batch cho thấy MAE tệ đi rõ rệt. Muốn thử miền `[-1, 1]` thì phải retrain từ đầu như một ablation riêng, không phải micro-adjust cho checkpoint hiện tại.

### Tăng stride dày hơn ngay lập tức

Đổi `train_stride` từ 8 xuống 4 có thể tăng lượng candidate khoảng gấp đôi, nhưng kéo theo build cache và train lâu hơn nhiều. Đây không còn là micro-adjust và chỉ nên xét sau khi các mục 1–4 đã thử xong.

## Kế hoạch thực hiện ngày mai

1. Sinh validation predictions từ checkpoint baseline và làm calibration theo từng head.
2. Kiểm chứng calibration bằng validation held-out theo bệnh nhân trước khi refit toàn bộ validation.
3. Thêm `margin` tùy chọn vào `IQARankingLoss`, mặc định `0.0` để tương thích ngược.
4. Chạy ablation R3 (`lambda_rank=0.5`, `margin=0.01`) với comment riêng.
5. Nếu R3 không cải thiện validation, chạy R1 (`lambda_rank=0.5`, margin 0).
6. Chỉ sau khi chốt ranking loss mới thử candidate weighting hoặc train crop 320.
7. Chạy test cuối một lần cho cấu hình được chọn bằng validation và so với baseline.

## Artifact cần giữ không đổi khi ablation

- Baseline checkpoint và `metrics.csv`.
- Candidate cache `results/Grader/candidates_4de8b0a231`.
- `splits.json` của Stage 1A.
- Denoiser checkpoint `best_robust`.
- Seed và cấu hình train ngoài biến đang ablation.

Nguyên tắc này giúp mọi khác biệt về validation có thể quy cho thay đổi đang thử, thay vì khác biệt dữ liệu hoặc split.
