# Tổng hợp run CPI ARDL–FFNN benchmark01

Run: `cpi-ardl-ffnn-benchmark-01`. Trạng thái manifest: **success**. Pipeline: `ardl-ffnn-benchmark`.
Chỉ tổng hợp run này, không thay cấu hình đại diện bằng best-test của run cũ.

## Kết quả chính — cấu hình chọn bằng validation

| Mô hình | Cấu hình | RMSE validation TB | RMSE test TB ± SD | MAE test | MAPE test (%) | DA test (%) | R² test |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARDL truyền thống | `hqic` | 0.551157 | 0.521062 ± — | 0.381257 | 154.684 | 66.038 | 0.139236 |
| LSTM | `h64_tanh_lr0p001` | 0.510430 | 0.533604 ± 0.007268 | 0.388970 | 121.806 | 69.434 | 0.097166 |
| VAR-NN | `h32_tanh_lr0p003` | 0.533427 | 0.554262 ± 0.020245 | 0.413821 | 184.210 | 70.189 | 0.025013 |
| Proposed ARDL–FFNN | `h64_tanh_lr0p003` | 0.495877 | 0.591550 ± 0.076833 | 0.453536 | 217.283 | 68.302 | -0.124371 |

ARDL–HQIC có RMSE test thấp nhất trong bốn cấu hình đại diện, tiếp theo LSTM,
VAR-NN và Proposed. Proposed đạt validation RMSE tốt nhất giữa các mô hình
nhưng không giữ được thứ hạng đó trên test. Đây là kết quả của giao thức đã
chốt; không đổi winner dựa trên test.

Neural: tính metric riêng từng seed rồi lấy mean/SD (ddof=1), không chọn seed
tốt nhất. ARDL xác định: một kết quả, count1 và SD để trống. Metric chính
không phải metric ensemble. MAPE có thể lớn vì target CPI gần0.

## Dữ liệu và giao thức

- Panel `cpi_forecast_4_features.csv`, target `cpi_mom_inflation`.
- Inputs: `broad_money`, `wti`, `policy_rate`, `USDVND`.
- Train gốc251 tháng1995-01–2015-11; transformed train250 dòng.
- Validation55 tháng2015-12–2020-06; test54 tháng2020-07–2024-12.
- Hold-back6;244 mẫu selection,299 mẫu refit, giống nhau giữa tất cả mô hình.
- Mỗi neural model có9 cấu hình16/32/64 nút × LR .0003/.001/.003, tanh,5seed7/42/123/2024/2025.
- Neural MinMax[-1,1] fit train ban đầu, frozen khi refit; L2/dropout0, batch32, shuffleTrue, max100epoch, ES ngoài patience12/min_delta1e-5, không ReduceLR.
- ARDL: AIC/BIC/HQIC chọn lag trên train, refit hệ số giữ orders; không áp scaler neural/ES.
- Rolling one-step dùng actual lịch sử trước origin; test không chọn LagSpec, epoch hay configuration.
- Panel SHA256: `03cd438c451af4602ccb94884804264f4cbb9fceb4d6a9f249267852b95e9f6c`.
- Plan SHA256: `ea4e68e1551f8d3b0f2735026cb8caf8ef594a90ef61c37fa7a1141d1cbda27a`.

## Cấu hình, bộ lag và epoch được chọn

### Proposed — 64 nút, tanh, LR .003

- Target lags: `(1, 2, 3, 4, 5, 6)`.
- Exog lags: `{'broad_money': (1, 2, 3), 'wti': (1,), 'policy_rate': (1, 2, 3), 'USDVND': (1, 2)}`.
- 15 inputs,1 output,1089 tham số/seed.

### VAR-NN — 32 nút, tanh, LR .003

- Train-only VAR AIC chọn p=6 trong tập1..6. Cả5 biến dùng lag1–6,30 inputs.
- 5 outputs,1157 tham số/seed; loss MSE chung5 biến đã scale, metric chỉ chấm target.

### LSTM — 64 units, LR .001

- Lookback6 ×5 biến,1 output,17985 tham số/seed; tanh/recurrent sigmoid.

### ARDL truyền thống — HQIC

- Target lags: `[1, 2]`.
- Exog lags: `{'broad_money': [1, 2], 'wti': [], 'policy_rate': [1, 2, 3], 'USDVND': []}`.
- 8 hệ số gồm intercept. Coefficients: [coefficients.csv](ardl/hqic/coefficients.csv).

| Seed | Proposed epoch refit | VAR-NN epoch refit | LSTM epoch refit |
| --- | ---: | ---: | ---: |
| 7 | 9 | 29 | 11 |
| 42 | 9 | 33 | 12 |
| 123 | 14 | 39 | 22 |
| 2024 | 11 | 20 | 24 |
| 2025 | 12 | 36 | 16 |

## Test theo từng seed — cấu hình đại diện

| Seed | Proposed RMSE | VAR-NN RMSE | LSTM RMSE |
| --- | ---: | ---: | ---: |
| 7 | 0.530448 | 0.579374 | 0.534723 |
| 42 | 0.591613 | 0.539056 | 0.545791 |
| 123 | 0.582476 | 0.572558 | 0.527934 |
| 2024 | 0.719718 | 0.544909 | 0.529440 |
| 2025 | 0.533494 | 0.535413 | 0.530132 |

Proposed có SD test lớn nhất, đặc biệt seed2024 RMSE .719718. Đây là độ biến
động qua seed của cấu hình đã chọn, chưa đủ để quy nguyên nhân là overfitting.

## Ensemble — metric khác bảng chính

| Mô hình | RMSE test của mean prediction | MAE test của mean prediction |
| --- | ---: | ---: |
| Proposed ARDL–FFNN | 0.579002 | 0.438812 |
| VAR-NN | 0.532038 | 0.386771 |
| LSTM | 0.531258 | 0.386763 |
| ARDL truyền thống | 0.521062 | 0.381257 |

## Toàn bộ cấu hình, giữ nguyên lựa chọn validation

### Proposed ARDL–FFNN

| Cấu hình | Rank validation | RMSE validation | RMSE test | MAE test | Chọn |
| --- | ---: | ---: | ---: | ---: | --- |
| `h16_tanh_lr0p0003` | 8 | 0.514750 | 0.529739 | 0.385314 |  |
| `h16_tanh_lr0p001` | 5 | 0.505820 | 0.525625 | 0.381828 |  |
| `h16_tanh_lr0p003` | 2 | 0.497932 | 0.518830 | 0.376239 |  |
| `h32_tanh_lr0p0003` | 9 | 0.519475 | 0.512152 | 0.365068 |  |
| `h32_tanh_lr0p001` | 7 | 0.508171 | 0.514173 | 0.367212 |  |
| `h32_tanh_lr0p003` | 4 | 0.502436 | 0.540393 | 0.397799 |  |
| `h64_tanh_lr0p0003` | 6 | 0.506539 | 0.524642 | 0.373333 |  |
| `h64_tanh_lr0p001` | 3 | 0.499434 | 0.514495 | 0.364813 |  |
| `h64_tanh_lr0p003` | 1 | 0.495877 | 0.591550 | 0.453536 | ✓ |

### VAR-NN

| Cấu hình | Rank validation | RMSE validation | RMSE test | MAE test | Chọn |
| --- | ---: | ---: | ---: | ---: | --- |
| `h16_tanh_lr0p0003` | 9 | 0.599969 | 0.677638 | 0.521934 |  |
| `h16_tanh_lr0p001` | 5 | 0.543699 | 0.585052 | 0.435017 |  |
| `h16_tanh_lr0p003` | 3 | 0.538073 | 0.562624 | 0.414453 |  |
| `h32_tanh_lr0p0003` | 8 | 0.560628 | 0.587082 | 0.431271 |  |
| `h32_tanh_lr0p001` | 2 | 0.536203 | 0.556783 | 0.413737 |  |
| `h32_tanh_lr0p003` | 1 | 0.533427 | 0.554262 | 0.413821 | ✓ |
| `h64_tanh_lr0p0003` | 7 | 0.548060 | 0.541245 | 0.400367 |  |
| `h64_tanh_lr0p001` | 4 | 0.539358 | 0.536434 | 0.401033 |  |
| `h64_tanh_lr0p003` | 6 | 0.547937 | 0.566490 | 0.431441 |  |

### LSTM

| Cấu hình | Rank validation | RMSE validation | RMSE test | MAE test | Chọn |
| --- | ---: | ---: | ---: | ---: | --- |
| `h16_tanh_lr0p0003` | 9 | 0.532458 | 0.564690 | 0.407927 |  |
| `h16_tanh_lr0p001` | 6 | 0.515706 | 0.528810 | 0.381044 |  |
| `h16_tanh_lr0p003` | 2 | 0.512094 | 0.518867 | 0.377041 |  |
| `h32_tanh_lr0p0003` | 8 | 0.524818 | 0.552137 | 0.400457 |  |
| `h32_tanh_lr0p001` | 5 | 0.514807 | 0.523792 | 0.377319 |  |
| `h32_tanh_lr0p003` | 7 | 0.516621 | 0.526527 | 0.377188 |  |
| `h64_tanh_lr0p0003` | 3 | 0.512350 | 0.538348 | 0.393631 |  |
| `h64_tanh_lr0p001` | 1 | 0.510430 | 0.533604 | 0.388970 | ✓ |
| `h64_tanh_lr0p003` | 4 | 0.513036 | 0.517772 | 0.374010 |  |

### ARDL truyền thống

| Cấu hình | Rank validation | RMSE validation | RMSE test | MAE test | Chọn |
| --- | ---: | ---: | ---: | ---: | --- |
| `aic` | 2 | 0.551392 | 0.563902 | 0.416379 |  |
| `bic` | 3 | 0.574696 | 0.532799 | 0.393470 |  |
| `hqic` | 1 | 0.551157 | 0.521062 | 0.381257 | ✓ |

Proposed32/.0003 đạt test RMSE .512152 nhưng validation .519475, xếp9/9,
nên không là đại diện. Proposed32/.001 tái lập test RMSE .514173 của run cũ,
nhưng xếp7/9 trên validation. Các số này chỉ để nhìn độ nhạy cấu hình,
không dùng để thay thế bảng chính đã chọn bằng validation.

## Thời gian và số fit

- Log `/usr/bin/time`:43 phút11.49 giây, exit0, peak RSS7278944KiB ≈6.94GiB.
- Cả30 trial đều có runtime_scope=complete; tổng thời gian dưới đây là tổng
  các stage, khác wall-clock toàn run do preprocessing/reporting overhead.

| Mô hình | Selection fits | Refit fits | Tổng fits | Runtime stage (phút) |
| --- | ---: | ---: | ---: | ---: |
| Proposed ARDL–FFNN | 720 | 45 | 765 | 30.69 |
| VAR-NN | 45 | 45 | 90 | 5.22 |
| LSTM | 45 | 45 | 90 | 6.78 |
| ARDL truyền thống | 3 | 3 | 6 | 0.10 |

945 neural fits; ARDL có6 fit cấp ngoài, không bao gồm các hồi quy nội bộ
của IC search. Proposed dùng nhiều fit hơn dù cùng9 cấu hình mạng vì còn
tìm16 LagSpec/configuration. LSTM/VAR-NN/Proposed khác loss/số đầu ra và
số tham số; không mô tả đây là cùng ngân sách tính toán.

## Trực quan và dữ liệu kiểm chứng

![Forecast các cấu hình chọn bằng validation](summary_selected_test_forecasts.png)

Đường prediction neural trong hình là trung bình5 seed, vùng tô ±1 SD
qua seed; đây không phải khoảng dự báo hoặc khoảng tin cậy95%. Metric
trong bảng chính vẫn là mean metric từng seed.

![Grid cấu hình validation/test](summary_configuration_grid.png)

Dấu * chỉ cấu hình thắng validation trên cả hai phía; không đánh dấu
best-test thành winner.

- [Metric từng seed tính lại từ forecast](verified_forecast_metrics.csv).
- [Metric mọi cấu hình đã kiểm chứng](verified_configuration_metrics.csv).
- [Bảng test cấu hình đại diện](selected_test_summary.csv).
- [Cấu hình đại diện nguồn](selected_configurations.csv).
- [Ranking validation nguồn](configuration_ranking.csv).
- [Audit huấn luyện](training_audit.csv).
- [Efficiency nguồn](efficiency_summary.csv).
- [Manifest](manifest.json).

## Kiểm tra và giới hạn

Đã xác nhận276 hàng metric seed/split từ15042 hàng forecast; đủ9/9/9/3
cấu hình,55/54 ngày validation/test,5 seed mỗi neural và1 kết quả mỗi ARDL.
Đã tính lại RMSE/MAE/MAPE/R²/DA và SD, đối chiếu cả60 dòng aggregate, xác
nhận cấu hình thắng là minimum mean validation RMSE và tất cả mẫu học244/299.
Không fit lại model hoặc sửa checkpoint/kết quả nguồn.

Snapshot panel và test đã được dùng trong các lượt trước; báo cáo này
không khẳng định một holdout mới chưa từng xem. Source release timing chưa
được xác minh theo audit. Kết quả hiện tại chưa hỗ trợ kết luận Proposed
vượt các benchmark trên test; không loại seed hoặc đổi quy tắc chọn để
làm thay đổi kết luận này.

- [Bảng RMSE/MSE theo toàn bộ30 cấu hình](RMSE_MSE_BY_CONFIGURATION.md).
