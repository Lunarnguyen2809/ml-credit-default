# Kết quả trước khi sửa theo nhận xét của thầy (#62)

Chép nguyên `results/*.csv` tại commit `85a5ec2` (bài giữa kỳ). Chỉ để lập bảng trước/sau, không chạy lại hay sửa.

Cấu hình khi đó: loại 35 dòng trùng (29.965 dòng), EDUCATION {0,5,6} gộp vào 4, scale cả cột one-hot,
PAY_1..6 dạng số, GaussianNB, SMOTENC chạy trên dữ liệu thô.

`metrics.load_results()` chỉ đọc `results/results*.csv` nên không lẫn các file này.
