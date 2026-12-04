# Trung bình qua tất cả cấu hình

Mỗi cấu hình neural đã được tính trung bình qua5seed; bảng này lấy thêm trung bình đều qua9 cấu hình neural của từng mô hình. ARDL trung bình qua3 tiêu chí xác định. Đây là chỉ số độ nhạy theo configuration plan, không phải forecast ensemble hoặc metric của cấu hình thắng validation.

| Mô hình | Số cấu hình | RMSE validation TB | MSE validation TB | RMSE test TB | MSE test TB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Proposed ARDL–FFNN | 9 | 0.505604 | 0.255759 | 0.530178 | 0.282501 |
| LSTM | 9 | 0.516924 | 0.267351 | 0.533838 | 0.285433 |
| ARDL | 3 | 0.559082 | 0.312694 | 0.539254 | 0.291122 |
| VAR-NN | 9 | 0.549706 | 0.303000 | 0.574179 | 0.332352 |

Proposed có mean test RMSE thấp nhất trên plan hiện tại; chênh với LSTM nhỏ và bảng này không chứng minh ý nghĩa thống kê. ARDL có3 lựa chọn khác loại so với9 cấu hình neural, nên không diễn giải đây là cùng phân bố cấu hình. Bảng chính của thí nghiệm vẫn là cấu hình được chọn bằng validation.

[CSV](mean_metrics_across_configurations.csv).
