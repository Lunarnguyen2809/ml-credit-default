# Nhận xét của thầy về bài giữa kỳ: rà soát và đề xuất sửa

Ngày 22/12/2026. Issue tổng: #62. Bài cuối kỳ vẫn dùng bộ dữ liệu này, nên các lỗi dưới đây cần sửa trước khi chạy tiếp.

Các ý của thầy được tóm lại từ bản ghi buổi nhận xét (bản ghi khá nhiễu), không phải lời nguyên văn. Mọi con số trong file này t tính lại trên dữ liệu gốc 30.000 dòng; SMOTENC chạy với seed 0. Báo cáo LaTeX đang ở nhánh `synaamin/17-midterm-report` (PR #53), nên số dòng của các file `.tex` được tính theo nhánh đó.

Thầy khen việc **giữ lại sao kê âm**, nên phần này giữ nguyên.

## Tóm tắt

| # | Nhận xét | Kết luận | Issue |
|---|---|---|---|
| 1 | Không nên chuẩn hóa mọi cột, vì StandardScaler trên cột one-hot làm phóng đại nhóm hiếm | Đúng | #57 |
| 2 | PAY_1..6 không hoàn toàn có thứ tự | Đúng | #57 |
| 3 | Loại 35 dòng trùng có thể sai | Đúng | #56 |
| 4 | Gộp EDUCATION {0,5,6} vào 4 chưa chắc đúng | Đúng | #56 |
| 5 | Gaussian NB không hợp với cột rời rạc và one-hot | Đúng | #59 |
| 6 | Phần FAMD có phát biểu toán chưa chính xác | Đúng một phần: code đúng, diễn giải sai | #60 |
| 7 | Kết luận "không overfit" quá mạnh | Số liệu đúng, câu kết luận quá mạnh | #61 |
| + | (Nghi vấn) SMOTE chạy trước log/scale nên sinh điểm vô lý | Đúng | #58 |

## Chi tiết từng ý

### 1. Scale cả cột one-hot (#57)

- **Code:** `src/preprocess.py`, hàm `build_preprocessor`, chạy StandardScaler trên toàn bộ 33 cột. Báo cáo ghi điều này ở `03_dulieu.tex:156`.
- **Vì sao sai:** sau khi chuẩn hóa, giá trị 1 của một cột one-hot có tần suất p trở thành √((1−p)/p). Cột EDUCATION=4 (p ≈ 1,6%) lên khoảng 7,9; cột MARRIAGE=3 lên khoảng 8,9. Kết quả là nhóm hiếm nặng ngang LIMIT_BAL trong PCA, trong khoảng cách của SVM và trong số hạng phạt L1/L2.
- **Hệ quả đã thấy:** PC3 "99,4% là hồ sơ nhân khẩu" (`04_giamchieu.tex:59`) nhiều khả năng sinh ra từ chính lỗi này.

### 2. PAY không hoàn toàn có thứ tự (#57)

- **Code:** PAY_1..6 được đưa thẳng vào như biến số (`build_preprocessor`). LATE_TREND tính hệ số góc trên giá trị PAY thô (`add_derived_features`). FAMD cũng coi PAY là biến số (`src/reduce.py`, `FAMD_NUM`).
- **Số liệu:** tỉ lệ vỡ nợ theo PAY_1:

  | PAY_1 | −2 | −1 | 0 | 1 | 2 | 3 |
  |---|---|---|---|---|---|---|
  | Vỡ nợ | 13,2% | 16,8% | 12,8% | 33,9% | 69,1% | 75,8% |

  Ở ba mức −2/−1/0 tỉ lệ không đơn điệu, nên ba mức này là ba nhánh riêng, không phải ba bậc của một thang. Từ 1 trở lên (số tháng trễ) mới có thứ tự.
- **Phần không cần sửa:** N_LATE (số tháng có PAY ≥ 1) vẫn đúng.

### 3. Loại dòng trùng (#56)

- **Code:** `clean()` gọi `drop_duplicates`, loại 35 dòng.
- **Số liệu:** có 70 dòng nằm trong các nhóm trùng. 85,7% trong số đó có mọi BILL_AMT bằng 0, tức là khách không dùng thẻ. Hồ sơ thưa như vậy rất dễ trùng hệt nhau dù là hai người khác nhau, nhất là khi dữ liệu không có ID. Không nhóm trùng nào có hai nhãn khác nhau.
- **Mức ảnh hưởng:** tới số liệu thì nhỏ, nhưng về phương pháp thì việc loại trùng không có căn cứ.

### 4. Gộp EDUCATION (#56)

| EDUCATION | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Số dòng | 14 | 10.585 | 14.030 | 4.917 | 123 | 280 | 51 |
| Vỡ nợ | 0% | 19,2% | 23,7% | 25,2% | 5,7% | 6,4% | 15,7% |

Sau khi gộp {0,4,5,6}, nhóm này có 468 dòng và tỉ lệ vỡ nợ **7,1%**; đây là con số "7" thầy nhắc đến. Nhóm gộp khác hẳn các mã 1–3 (19–25%), và trong nhóm có cả những mã không có trong mô tả dữ liệu gốc.

### 5. Gaussian NB trên cột rời rạc (#59)

`build_naive_bayes` đưa cả 33 cột vào GaussianNB, gồm 9 cột one-hot và 6 cột PAY rời rạc. Mật độ Gauss không mô tả đúng biến 0/1, và chuẩn hóa trước không thay đổi được điều đó.

### 6. FAMD (#60)

Code (`fit_famd`, `famd_transform`) và công thức tổng quán tính bằng 30 đều **đúng**. Phần sai nằm ở cách diễn giải:

- **"Mức hiếm không bị thổi phồng"** (`02_lythuyet.tex:56`, docstring của `fit_famd`) là **sai**. Mỗi mức được mã hóa thành (x−p)/√p, nên khi mức đó xuất hiện, giá trị gần bằng 1/√p, rất lớn nếu p nhỏ. Mỗi mức đóng góp quán tính 1−p, tức là mức càng hiếm thì đóng góp càng nhiều. Đây là nhược điểm đã biết của MCA.
- **"FAMD coi mỗi biến phân loại là một biến, cân bằng với biến số"** (`02_lythuyet.tex:60`, `04_giamchieu.tex:57`) chưa chính xác. Tính trên toàn bộ dữ liệu, một biến phân loại có q mức đóng góp q−1 quán tính, không phải 1. Sự cân bằng chỉ đúng trên **từng trục**: biến số đóng góp r², biến phân loại đóng góp η², và cả hai đều ≤ 1.
- **Lời giải thích việc mất trục MARRIAGE** bằng "quán tính 6 so với 9" (`04_giamchieu.tex:68`) không phải nguyên nhân chính. Nguyên nhân chính là PCA đã chạy trên các cột one-hot bị chuẩn hóa (ý 1).

### 7. Kết luận overfit (#61)

Code đã so điểm train với validation. Chênh lệch PR-AUC của Logistic là +0,001 đến +0,009, của NB là −0,0005 đến +0,0048; cả hai đều không vượt độ lệch chuẩn giữa các seed. Vì chênh lệch nằm trong nhiễu, ta chỉ có thể nói "không thấy dấu hiệu overfit đáng kể", không thể khẳng định "không overfit" (`05_phanloai.tex:135, 137`, và notebook 03_logistic, 03_naive_bayes, 05_score_reg).

### Thêm: SMOTENC chạy trước log/scale (#58)

- **Code:** sampler được đặt trước bộ mã hóa (`sampler_stage="raw"`), còn 4 đặc trưng dẫn xuất được tính sẵn trước khi lấy mẫu.
- **Láng giềng do cột tiền quyết định:** độ lệch chuẩn của LIMIT_BAL là 129.760, của BILL_AMT1 là 73.658, của PAY_1 chỉ 1,12. Vì vậy khi chọn láng giềng kNN, các cột tiền gần như quyết định hết.
- **Mẫu tổng hợp không nhất quán:** đặc trưng dẫn xuất bị nội suy riêng thay vì tính lại từ cột gốc. Trong 16.705 mẫu tổng hợp, N_LATE không khớp với các cột PAY ở **36,5%** mẫu, UTIL_RATIO lệch hơn 1% ở 7,6% mẫu.

## Đề xuất sửa (thứ tự làm)

1. **#56 Làm sạch.** Làm trước, vì đổi tập dòng thì phải sinh lại splits và mọi kết quả đều đổi theo.
   - Thêm cờ `drop_duplicates` vào config, mặc định giữ dòng trùng, và chạy thêm bản bỏ trùng để so.
   - Xử lý EDUCATION theo phương án được chốt (xem mục "Cần chốt").
2. **#57 Tiền xử lý.**
   - Chỉ scale các cột liên tục; cột one-hot giữ nguyên 0/1.
   - Tách mỗi cột PAY_k thành cờ trạng thái {−2, −1, 0} cộng số tháng trễ `max(PAY_k, 0)`.
   - Tính LATE_TREND trên số tháng trễ.
   - Cập nhật `n_components_reduced` theo số chiều mới.
3. **#58 SMOTENC.**
   - Không đặt SMOTENC sau one-hot + scale (`sampler_stage="processed"`): Bích thử ở 7:3 seed 0 thì 8,7% mẫu có one-hot không hợp lệ, 37,6% có PAY lẻ.
   - Thứ tự đúng (theo góp ý của Bích ở #62): log và scale các cột liên tục, giữ SEX, EDUCATION, MARRIAGE và PAY_1..6 dạng mã category, chạy SMOTENC, đổi ngược về thang gốc, rồi mới tính đặc trưng dẫn xuất và one-hot.
4. **#59 Naive Bayes hỗn hợp.** Dùng Gaussian cho cột liên tục, CategoricalNB trên mã gốc cho cột rời rạc (không dùng Bernoulli trên từng cột one-hot vì đếm trùng cùng một biến), rồi cộng log-likelihood của hai phần.
5. **#60 FAMD.** Sửa diễn giải trong báo cáo và docstring, viết rõ công thức mã hóa.
6. **#61 Overfit.** Viết lại câu kết luận và thêm bảng train / CV / validation có độ lệch chuẩn. Phần này không cần chạy lại.
7. **Chạy lại và so sánh (#62).**
   - Lưu snapshot kết quả hiện tại để làm bản "trước".
   - Chạy ablation ở tỉ lệ 7:3 × 5 seed, bật từng thay đổi một, để biết mỗi thay đổi đóng góp bao nhiêu.
   - Chạy lại đầy đủ và lập bảng trước/sau.

### Thí nghiệm phải chạy lại

Gần như tất cả, vì bước làm sạch và tiền xử lý dùng chung cho mọi thí nghiệm:
- K1: NB, Logistic, SVM × 3 tỉ lệ × 2 dạng dữ liệu × 5 seed. SVM tốn thời gian nhất.
- K2, K3, `reduce_compare` (PCA, FAMD).
- Phân cụm, `score_reg`, `pred_vs_actual`, và các hình EDA phụ thuộc vào bước làm sạch.

### Báo cáo và slide phải sửa

- `02_lythuyet`: phần NB và FAMD.
- `03_dulieu`: danh sách bước làm sạch, pipeline, SMOTE, hình minh họa scale.
- `04_giamchieu`: phần PCA, FAMD và phân cụm.
- `05_phanloai`: mọi số liệu, phần overfit, K2.
- `06_tiendo`.
- README, `docs/plan.md`, `docs/progress.md`.
- Slide: PR #55 hiện chỉ có file PDF, nên cần sửa từ file nguồn.

## Cần chốt

Đây là đề xuất của t, Bích và Quỳnh Anh xem rồi bình luận ở #62 nhé.

| Việc | Đề xuất | Phương án khác |
|---|---|---|
| Nhánh gốc | Merge #53 trước, rồi tạo nhánh sửa từ main | Tạo nhánh từ `synaamin/17-midterm-report`: nhanh hơn, nhưng thành PR chồng lên PR |
| Dòng trùng | Giữ dòng trùng làm kết quả chính, chạy thêm bản bỏ trùng để so | Giữ dòng trùng, không so |
| EDUCATION | Tách 4 = "khác" và {0,5,6} = "không rõ", ghi rõ hai nhóm này vỡ nợ 5,7% và 7,5% | Giữ nguyên các mã 0..6 (mã 0 chỉ có 14 dòng, đều không vỡ nợ, nên cột one-hot không ổn định giữa các fold) |
| PAY | Cờ trạng thái {−2, −1, 0} cộng số tháng trễ, đúng gợi ý của thầy | One-hot toàn bộ giá trị PAY (66 cột, nhiều mức rất hiếm) |
| NB | Tự viết lớp `MixedNB` (khoảng 40 dòng) kèm test | Rời rạc hóa mọi cột rồi dùng CategoricalNB (mất thông tin của các cột tiền) |
