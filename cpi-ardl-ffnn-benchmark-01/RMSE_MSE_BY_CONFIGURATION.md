# RMSE và MSE theo từng cấu hình — CPI benchmark01

Run `cpi-ardl-ffnn-benchmark-01`, dữ liệu CPI, target `cpi_mom_inflation`.
Validation55 tháng2015-12–2020-06; test54 tháng2020-07–2024-12.

Các giá trị trong bảng là trung bình metric tính riêng từng seed. Neural có5
seed7/42/123/2024/2025; ARDL truyền thống có1 kết quả xác định mỗi tiêu chí.
Dấu ✓ giữ nguyên cấu hình được chọn bằng RMSE validation; không chọn lại bằng test.

| Mô hình | Node / tiêu chí | LR | RMSE validation | MSE validation | RMSE test | MSE test | Chọn validation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Proposed ARDL–FFNN | 16 | 0.0003 | 0.514750 | 0.265178 | 0.529739 | 0.281174 |  |
| Proposed ARDL–FFNN | 16 | 0.001 | 0.505820 | 0.255906 | 0.525625 | 0.277451 |  |
| Proposed ARDL–FFNN | 16 | 0.003 | 0.497932 | 0.247990 | 0.518830 | 0.269269 |  |
| Proposed ARDL–FFNN | 32 | 0.0003 | 0.519475 | 0.269979 | 0.512152 | 0.262545 |  |
| Proposed ARDL–FFNN | 32 | 0.001 | 0.508171 | 0.258276 | 0.514173 | 0.264516 |  |
| Proposed ARDL–FFNN | 32 | 0.003 | 0.502436 | 0.252519 | 0.540393 | 0.292708 |  |
| Proposed ARDL–FFNN | 64 | 0.0003 | 0.506539 | 0.256644 | 0.524642 | 0.275362 |  |
| Proposed ARDL–FFNN | 64 | 0.001 | 0.499434 | 0.249437 | 0.514495 | 0.264832 |  |
| Proposed ARDL–FFNN | 64 | 0.003 | 0.495877 | 0.245904 | 0.591550 | 0.354654 | ✓ |
| VAR-NN | 16 | 0.0003 | 0.599969 | 0.361133 | 0.677638 | 0.462063 |  |
| VAR-NN | 16 | 0.001 | 0.543699 | 0.296312 | 0.585052 | 0.343389 |  |
| VAR-NN | 16 | 0.003 | 0.538073 | 0.289862 | 0.562624 | 0.316962 |  |
| VAR-NN | 32 | 0.0003 | 0.560628 | 0.315496 | 0.587082 | 0.347038 |  |
| VAR-NN | 32 | 0.001 | 0.536203 | 0.287633 | 0.556783 | 0.310476 |  |
| VAR-NN | 32 | 0.003 | 0.533427 | 0.284615 | 0.554262 | 0.307534 | ✓ |
| VAR-NN | 64 | 0.0003 | 0.548060 | 0.300636 | 0.541245 | 0.293119 |  |
| VAR-NN | 64 | 0.001 | 0.539358 | 0.290977 | 0.536434 | 0.287951 |  |
| VAR-NN | 64 | 0.003 | 0.547937 | 0.300333 | 0.566490 | 0.322636 |  |
| LSTM | 16 | 0.0003 | 0.532458 | 0.283800 | 0.564690 | 0.319290 |  |
| LSTM | 16 | 0.001 | 0.515706 | 0.266060 | 0.528810 | 0.279672 |  |
| LSTM | 16 | 0.003 | 0.512094 | 0.262311 | 0.518867 | 0.269392 |  |
| LSTM | 32 | 0.0003 | 0.524818 | 0.275698 | 0.552137 | 0.305988 |  |
| LSTM | 32 | 0.001 | 0.514807 | 0.265078 | 0.523792 | 0.274396 |  |
| LSTM | 32 | 0.003 | 0.516621 | 0.266947 | 0.526527 | 0.277278 |  |
| LSTM | 64 | 0.0003 | 0.512350 | 0.262510 | 0.538348 | 0.289836 |  |
| LSTM | 64 | 0.001 | 0.510430 | 0.260542 | 0.533604 | 0.284776 | ✓ |
| LSTM | 64 | 0.003 | 0.513036 | 0.263214 | 0.517772 | 0.268271 |  |
| ARDL | AIC | — | 0.551392 | 0.304034 | 0.563902 | 0.317985 |  |
| ARDL | BIC | — | 0.574696 | 0.330275 | 0.532799 | 0.283875 |  |
| ARDL | HQIC | — | 0.551157 | 0.303774 | 0.521062 | 0.271506 | ✓ |

## Cách tính

Với mỗi seed: `MSE_s = mean((prediction - actual)^2)` và `RMSE_s = sqrt(MSE_s)`.
Sau đó lấy riêng `mean(MSE_s)` và `mean(RMSE_s)` qua5seed. Vì vậy **MSE trung
bình không bằng bình phương RMSE trung bình** khi các seed có sai số khác nhau.
ARDL chỉ có1 kết quả nên MSE bằng RMSE². RMSE có cùng đơn vị target; MSE là
bình phương đơn vị đó. Đây không phải metric của prediction ensemble.

Đã tính trực tiếp từ15042 dòng forecast, kiểm tra lại276 metric seed/split
và xác nhận RMSE khớp file nguồn. CSV tổng hợp còn có SD RMSE/MSE qua seed;
SD của ARDL để trống. Không fit lại hoặc thay kết quả nguồn.

- [CSV30 cấu hình](configuration_rmse_mse.csv).
- [CSV từng seed](configuration_rmse_mse_per_seed.csv).
- [Báo cáo run](README.md).
