# Tiến trình và ghi chú chung

Cập nhật lần cuối 2026-12-06. Trạng thái thật xem GitHub (issue, PR, milestone); file này chỉ là bản tóm tắt cho cả nhóm.

## 1. Các đợt

Hạn theo milestone GitHub (23:59 giờ VN), khớp `docs/plan.md` mục 7.1.

| Đợt | Hạn | Nội dung |
| --- | --- | --- |
| Đợt 0 – Khởi động | chưa đặt | Repo, xác nhận đề tài |
| Đợt 1 – Tiền xử lý | 18/11 | Đọc, làm sạch, đặc trưng, chia, pipeline, EDA, metric |
| Đợt 2 – Giảm chiều | 21/11 | PCA, FAMD, so sánh, t-SNE |
| Đợt 3 – 2 mô hình đầu | 24/11 | Naive Bayes, Logistic, tăng cường dữ liệu, đặc trưng dẫn xuất |
| Đợt 4 – Tài liệu giữa kỳ | 27/11 | Báo cáo, slide, README (hạn nộp 01/12) |
| Đợt 5 – Hoàn thiện phần bắt buộc | chưa đặt | SVM, phân cụm, mục 2.4, đối chứng FAMD, công bằng |
| Đợt 6 – Mở rộng (tùy chọn) | chưa đặt | LRT, cấu hình 2 tầng |
| Đợt 7 – Nộp cuối kỳ | chưa đặt | Báo cáo, slide, rà soát |

## 2. Issue theo đợt

Người: Bích = Lunarnguyen2809, Quỳnh Anh = QuynhRua, synaamin = synaamin.

| # | Đợt | Tên | Người | Trạng thái | PR |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | Khởi tạo repo | - | đóng | - |
| 2 | 0 | Xác nhận đăng ký đề tài | - | mở | - |
| 3 | 1 | Đọc dữ liệu và thống kê sơ bộ | Bích | đóng | #32 |
| 4 | 1 | Làm sạch dữ liệu | Bích | đóng | #32 |
| 5 | 1 | Trích xuất 4 đặc trưng dẫn xuất | synaamin | đóng | #31 |
| 6 | 1 | Chia dữ liệu 3 tỉ lệ × 5 seed | synaamin | đóng | #31 |
| 7 | 1 | Pipeline mã hóa, log và scale | Quỳnh Anh | đóng | #35 (thay #34, #34 chưa đóng) |
| 8 | 1 | EDA và thống kê từng trường | Bích | đóng | #33 |
| 9 | 1 | Hàm metric chung và results.csv | synaamin | đóng | #31 |
| 10 | 2 | PCA | Bích | đóng | #36 |
| 11 | 2 | FAMD | Bích | đóng | #36 |
| 12 | 2 | So sánh PCA và FAMD, thêm t-SNE | synaamin | đóng | #40 (đã merge) |
| 13 | 3 | Naive Bayes | Bích | đóng | #38 |
| 14 | 3 | Logistic Regression | synaamin | đóng | #44 (đã merge) |
| 15 | 3 | So sánh tăng cường dữ liệu B0/B1/B2 | synaamin | mở | #45 (đã merge) |
| 16 | 3 | So sánh có và không có đặc trưng dẫn xuất | Quỳnh Anh | đóng | #42 (đã merge) |
| 17 | 4 | Báo cáo giữa kỳ | Quỳnh Anh | mở | - |
| 18 | 4 | Slide giữa kỳ | Quỳnh Anh | mở | #55 (mở) |
| 19 | 4 | README và kiểm tra tái lập | Quỳnh Anh | mở | - |
| 20 | 5 | SVM RBF | Quỳnh Anh | đóng | #49 (đã merge) |
| 21 | 5 | Phân cụm GMM và K-Means | Bích | đóng | #39 |
| 22 | 5 | Mục 2.4(b): dự đoán so với thực tế | Bích | đang làm (NB + Logistic xong, SVM chờ #49) | (sắp mở) |
| 23 | 5 | Mục 2.4(c): hồi quy trên score | synaamin | mở | #46 (mở) |
| 24 | 5 | Phân loại đối chứng bằng FAMD | Quỳnh Anh | mở | - |
| 25 | 5 | Đánh giá công bằng | Quỳnh Anh | mở | - |
| 26 | 6 | Cổng kiểm tra tương tác (LRT) | synaamin | mở | - |
| 27 | 6 | Cấu hình 2 tầng M1, M2, M4, M4' | synaamin | mở | - |
| 28 | 7 | Báo cáo cuối kỳ | - | mở | - |
| 29 | 7 | Slide cuối kỳ | - | mở | - |
| 30 | 7 | Rà soát cuối | - | mở | - |

## 3. Ghi chú chung

### Quy ước
- Không commit `plan/` cá nhân (đã gitignore). Ghi chú cần cả nhóm biết thì ghi vào file này.
- Mỗi PR thêm hàm dùng chung vào `src/` thì thêm test trong `tests/` bằng dữ liệu giả; CI chạy `pytest`.
- `data/` bị gitignore: mỗi người tự sinh lại splits sau khi `clean` (xem README mục 4, phần phân hoạch train/validation).
- Nên chạy notebook bằng kernel của venv repo (cần `imblearn` và các gói trong `requirements.txt`), kernel Python hệ thống có thể thiếu gói.
- Kết quả thí nghiệm: mỗi mô hình một file `results/results_<model>.csv` (do `models.run_classification` chọn đường dẫn, ghi bằng `metrics.log_result`), gộp lại bằng `metrics.load_results()`.
- Ngưỡng: 0 cho `decision_function` (SVM), 0,5 cho xác suất (NB, Logistic), xem `models.score_function`. Ngưỡng tối ưu F1 chọn bằng `models.choose_threshold` (plan.md mục 4.4, 6.2); bảng so sánh cuối nên dùng `thr_source="oof"` (xem Naive Bayes bên dưới).
- PR sửa code dùng chung (`preprocess.py`, `data.py`, `metrics.py`, `models.py`) chờ 1 approve hoặc 24 giờ; PR chỉ đụng module của mình thì tự kiểm tra rồi merge.
- Fit mọi bước (scaler, PCA, FAMD, GMM) trên train, validation chỉ transform.

### Quyết định và lưu ý từ các issue đã xong
- (#3, #4, #56, Bích) `clean`: EDUCATION 4 = khác giữ riêng, {0,5,6} -> 5 = không rõ; MARRIAGE 0 gộp vào 3; 35 dòng trùng **giữ lại** (cờ `drop_duplicates`), còn đủ 30 000 dòng, 34 chiều. Trước #56: gộp {0,5,6} vào 4 và loại trùng (29 965 dòng, 33 chiều); PR-AUC trung bình 5 seed của NB, Logistic đổi không quá 0,0001 (`results/ablation_clean_7-3.csv`); `clean()` không reset index nên split lưu nhãn `.index` và truy cập bằng `.loc`, không dùng `.iloc`; sao kê âm (`BILL_AMT < 0`) chỉ đếm, không loại; trả bản sao, không sửa đầu vào. Cột `PAY_0` đổi thành `PAY_1`, bỏ `ID`, nhãn tên `default`.
- (#57, synaamin) `build_preprocessor`: chỉ scale cột liên tục (`ContinuousScaler`), cột 0/1 giữ nguyên; PAY_k thành 3 cờ trạng thái (−2, −1, 0) + số tháng trễ `max(PAY_k, 0)`; LATE_TREND tính trên số tháng trễ; 52 chiều, `n_components_reduced` = 17 (90% phương sai ở seed 0; nhãn `pca11` giữ nguyên để khớp CSV). Ở 7:3 × 5 seed, siêu tham số cố định, PR-AUC so với bản cũ: Logistic +0,025 và NB +0,008 (tăng ở cả 5 seed), SVM không đổi rõ (mẫu con 5.000 dòng); mức tăng đến từ việc tách PAY, thôi scale one-hot gần như không đổi điểm (`results/ablation_preprocess_7-3.csv`). Trục hồ sơ MARRIAGE ở PC3 biến mất, PC3 giờ là LATE_TREND. Lưu ý: Logistic solver saga chậm hơn hàng chục lần trên đặc trưng mới (7:3 seed 0, C=1 L2: dưới 1 giây thành 30–40 giây), cần tính trước khi chạy lại K1.
- (#58, synaamin) B2 dùng `ScaledSMOTENC`: láng giềng tìm trên cột tiền/AGE đã log + scale, hồ sơ và PAY_1..6 là category, đổi về thang gốc rồi tính lại đặc trưng dẫn xuất. Ở 7:3 × 5 seed, tỉ lệ mẫu tổng hợp có N_LATE không khớp PAY giảm từ 37% xuống 0. PR-AUC so với SMOTENC cũ (cùng tiền xử lý #57): Logistic +0,017 (5/5 seed), NB +0,002 (3/5); nhưng vẫn thấp hơn B0 ở cả 5 seed (Logistic −0,010, NB −0,002), nên chưa có lý do đổi kết luận giữ B0 (`results/ablation_smotenc_7-3.csv`, siêu tham số cố định; `03b_balancing` chưa chạy lại).
- (#8, Bích) Histogram trước/sau chuẩn hóa trong EDA dùng bản tạm `signed_log` + `StandardScaler` fit trên toàn bộ, chỉ để mô tả, không dùng cho huấn luyện (có `TODO(#7)` trong `src/eda.py`: đổi sang `build_preprocessor` của #7).
- (#60, Bích) FAMD: mã hóa (x − p)/√p, mỗi mức có quán tính 1 − p nên mức **hiếm nặng hơn**; biến q mức nặng q − 1, cân bằng với biến số chỉ đúng trên từng trục (r², η² ≤ 1; `reduce.axis_links`). Trên dữ liệu của báo cáo giữa kỳ, trục MARRIAGE–AGE của PC3 không mất ở FAMD mà lùi xuống F4 (tương quan 0,90); PC3 nổi lên do chuẩn hóa one-hot: giữ 0/1 thì trục này xuống TP5 (với tiền xử lý từ #57 cũng ở TP5). Kiểm lại: `python -m scripts.check_famd_axes [--cu]`.
- (#10, #11, Bích) Giảm chiều: PCA chạy trên đầu ra của `build_preprocessor` (52 chiều từ #57; số trong `02_reduce` hiện là bản 33 chiều); FAMD (prince) chạy trên dữ liệu hỗn hợp chưa one-hot, cột tiền qua `signed_log` để so sánh công bằng với PCA. FAMD phải ép cột số sang float (prince coi cột int là category). Transform val/test bằng `famd_transform` (hàm này đã dùng thống kê train `model.p_train_`), không dùng `.transform` của prince. `famd_transform` và `reduce.py` dựa vào thuộc tính nội bộ của prince (`num_scaler_`, `scaler_`, `column_weight_`, `svd_.V`, `one_hot_columns_`, `percentage_of_variance_`, `column_coordinates_`) nên `requirements.txt` pin `prince>=0.23,<0.24`; test đối chiếu với prince trên train ở `tests/test_reduce_core.py`.
- (#21, Bích) GMM dễ suy biến (thành phần co về không gian con one-hot / PAY = 0, k = 9, 10 phụ thuộc khởi tạo). Cách xử lý: `reg_covar` 1e-2, `n_init` 5 dùng chung cho chọn k và fit cuối, chọn k theo độ ổn định giữa 5 seed (`k_stability`, `choose_k_stable`, ARI trung bình giữa các seed ≥ 0,8): k = 4, không theo BIC nhỏ nhất (BIC còn giảm tới k = 10), kiểm tra bằng `gmm_degeneracy`, `apply_mapping` cho validation. GMM của #21 không dùng làm tầng 1 của mô-đun 2 tầng: tầng 1 fit GMM riêng trên khối A, chỉ dùng lại hàm.
- (#21, Bích) Phân cụm bỏ qua nhãn; nhãn chỉ dùng để đánh giá (tỉ lệ vỡ nợ từng cụm, chi-bình phương, ARI, NMI).
- (#22, Bích) K1b (7:3, 33 chiều, ngưỡng oof): NB và Logistic bỏ sót chung khoảng 91% false negative (788 trên 864 và 863); NB dự đoán thấp xác suất vỡ nợ (xác suất trung bình 0,140 so với tỉ lệ thật 0,221, ECE 0,091), Logistic được hiệu chuẩn tốt (ECE 0,015).
- (#8, #21, Bích) Hình lưu trong `results/figures/`, notebook chèn bằng link markdown, không nhúng base64; nhận xét theo số thật sau khi chạy.
- (#59, Bích) `build_naive_bayes` trả về `MixedNB`: Gauss cho cột liên tục, phân phối rời rạc (Laplace `alpha`) cho SEX/EDUCATION/MARRIAGE/PAY_1..6/N_LATE giữ mã gốc; tiên nghiệm chỉ tính một lần. `build_pipeline` tự dùng `build_nb_preprocessor` (27 cột) ở dạng `full`; ở `pca11` mô hình là GaussianNB thuần. 7:3 × 5 seed, có dò lưới, so với GaussianNB trên 52 cột: PR-AUC 0,502 → 0,514 (5/5 seed), F1 oof 0,522 → 0,535, ROC-AUC 0,760 → 0,757, Brier 0,160 → 0,174 (xấu hơn, không tốt hơn bộ dự đoán hằng số 0,172) nên chỉ dùng điểm NB để xếp hạng. Lý do: `PAY_1..6` và `N_LATE` lặp cùng thông tin; giữ nguyên siêu tham số, bỏ `N_LATE` thì Brier 0,165, bỏ `PAY_2..6` thì 0,150 (`scripts/nb_brier.py`, `results/nb_brier_7-3.csv`). Bỏ đặc trưng dẫn xuất lại nhỉnh hơn (0,516, 5/5 seed): kết luận K3 cho NB sẽ đổi (`results/ablation_nb_7-3.csv`). K1 của NB trong `results_naive_bayes.csv` đã là số mới; dòng K3 trong file đó và Logistic, SVM vẫn là số cũ, **đừng so NB mới với hai mô hình kia**. Các script ablation #56–#58 ghim GaussianNB để tái lập.
- (#13, Bích) Naive Bayes: lưới `var_smoothing` mở rộng tới 10 (lưới cũ tới 0,1 thì cả 30 lượt đều chọn biên 0,1). K1 đã chạy lại với `thr_source="oof"` (#22; trước đó `val`, lạc quan; PR-AUC, ROC-AUC, Brier không đổi, chỉ `thr_f1` và `val_opt_*` đổi). Bảng so sánh cuối dùng `thr_source="oof"` (ngưỡng F1 từ dự đoán out-of-fold, không nhìn nhãn validation); ưu tiên metric không phụ thuộc ngưỡng (PR-AUC, ROC-AUC, Brier), F1@0,5 chỉ là cột phụ.

## 4. Cách cập nhật

Ai xong issue thì sửa dòng tương ứng ở mục 2 (trạng thái, PR) và ngày ở đầu file, trong cùng PR đóng issue đó. Ghi chú mới cần cả nhóm biết thì thêm vào mục 3.
