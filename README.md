# Dự đoán vỡ nợ thẻ tín dụng (Taiwan Credit Default)

Bài tập lớn môn Machine Learning – bài toán phân loại nhị phân

## 1. Dữ liệu

Nguồn: UCI Machine Learning Repository – Default of Credit Card Clients (id 350)
Trang dữ liệu: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

Repo **KHÔNG** chứa file dữ liệu (theo yêu cầu của đề). Cách tải:

**Cách 1 – tải thủ công:**
Vào trang dữ liệu ở trên, bấm Download, giải nén và đặt file `default of credit card clients.xls` vào thư mục `data/raw/`.

**Cách 2 – dòng lệnh:**

```bash
mkdir -p data/raw
curl -L -o data/raw/uci350.zip "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
unzip data/raw/uci350.zip -d data/raw/
```

(nếu link thay đổi, dùng cách 1)

Mô tả: 30.000 khách hàng, 23 thuộc tính, nhãn `default payment next month`
(1 = vỡ nợ tháng 10/2005). File `.xls` có dòng tiêu đề kép, đọc bằng
`pd.read_excel(path, header=1)` – đã viết sẵn trong `src/data.py`.

## 2. Cài đặt

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Yêu cầu Python 3.11 trở lên (prince 0.23.x cần Python ≥ 3.11).

Lưu ý Windows: `clean()` in tiếng Việt ra console; nếu console dùng cp1252 sẽ báo
`UnicodeEncodeError`. Bật UTF-8 trước khi chạy script:

```bat
set PYTHONUTF8=1
```

```powershell
$env:PYTHONUTF8=1
```

## 3. Cách tổ chức

```text
configs/experiment.yaml   seed, tỉ lệ chia, lưới siêu tham số – mọi thí nghiệm đọc từ đây
docs/                     kế hoạch, tiến trình và tài liệu (docs/plan.md, docs/progress.md)
data/                     dữ liệu (không đưa lên git)
  raw/                    file gốc tải từ UCI
  splits/                 index train/validation đã chia (sinh bởi src/preprocess.py)
  models/                 GMM, K-Means, preprocessor, PCA đã fit (joblib, gitignore, sinh lại bằng notebooks/04_cluster.ipynb)
src/
  config.py               đọc file cấu hình
  data.py                 đọc dữ liệu gốc, thống kê sơ bộ (summarize, label_distribution)
  preprocess.py           làm sạch (clean, negative_bill_ratio), đặc trưng dẫn xuất, chia dữ liệu, pipeline mã hóa/scale
  eda.py                  thống kê và biểu đồ EDA trên dữ liệu đã làm sạch (describe_numeric, default_rate_by, make_all_figures, ...)
  reduce.py               PCA (#10), FAMD (#11), hàm vẽ/đo dùng chung, bảng so sánh PCA–FAMD (`compare_reductions`) và `plot_tsne` (#12)
  cluster.py              GMM, K-Means: chọn k (k_stability: BIC + ARI giữa các seed), kiểm tra suy biến GMM, chỉ số chất lượng, quan hệ cụm - nhãn, hồ sơ cụm, hình, lưu/nạp mô hình (#21)
  models.py               `build_naive_bayes` (#13; từ #59 là `MixedNB`: Gauss cho cột liên tục, rời rạc cho hồ sơ/PAY/N_LATE, tiền xử lý riêng `preprocess.build_nb_preprocessor`), `build_logistic(params=None, class_weight=None)` (xong, #14: saga, max_iter=5000; `class_weight="balanced"` cho B1); `build_svm_rbf(params=None, class_weight=None)` (xong, #20: `SVC(kernel="rbf", cache_size=1000)`, không bật `probability` nên dùng `decision_function`, ngưỡng 0, Brier = nan; dò lưới trên mẫu con `grid_subsample` rồi fit lại trên toàn train). Phần dùng chung: `prefix_grid`, `tune`, `choose_threshold`, `score_function`, `build_pipeline`, `run_classification` (chạy 1 kịch bản, mặc định K1: tỉ lệ × dạng dữ liệu × seed → dò lưới → ghi `results/results_<model>.csv`). Móc mở rộng của `run_classification`: `sampler` (factory(seed), vd SMOTENC cho B2), `sampler_stage` ("raw" trước preprocessor, mặc định | "processed" sau scaler, trước PCA/model), `pipeline_factory` (callable(est, data_form, cfg, seed) → Pipeline, cho FAMD-11/không SEX; không dùng chung với `sampler`/`sampler_stage` → ValueError), `drop_cols` (vd `("SEX",)` cho K7; cũng lọc cột đó khỏi `categorical_features` của SMOTENC), `tune_subsample` (dò lưới trên mẫu con phân tầng rồi fit lại trên toàn train; tự lấy `grid_subsample` của SVM), `scenario` (nhãn kịch bản, nằm trong khóa thay thế), `thr_source` ("val" mặc định, `val_opt_*` lạc quan | "oof", nên dùng cho bảng so sánh cuối). `balancing` là nhãn (nhãn "B2*" mà thiếu `sampler`/`pipeline_factory` → ValueError; B1 → `build_logistic(class_weight="balanced")`, B2 → `sampler`). Quy ước lưới: khóa dạng `model__<tham số>` (config dùng khóa trần, đi qua `prefix_grid`)
  balancing.py            K2 (#15): `ScaledSMOTENC` / `make_smotenc(seed)` (B2, 1:1; nội suy trên thang log + scale, hồ sơ và PAY là category, tính lại đặc trưng dẫn xuất cho mẫu tổng hợp, #58), `class_counts`, `augmentation_counts` (số mẫu trước/sau, cả từng fold), `run_balancing` (B0/B1/B2 → `results/results_balancing.csv`, scenario K2)
  evaluate.py             K1b (#22): registry `MODELS` (NB, Logistic; SVM thêm 1 dòng khi #49 merge), `fit_run` fit lại mô hình tốt nhất của K1 (kiểm tra tái lập PR-AUC với CSV), confusion matrix, ROC/PR, calibration + ECE/Brier, phân tích false negative (2 ngưỡng: mặc định, oof)
  metrics.py              hàm tính metric, ghi results (`log_result`) và gộp các file kết quả (`load_results`)
  score_reg.py            mục 2.4(c) (xong, #23): `make_score_target`, `fit_regressors` (Ridge, K-NN), `run_score_regression` (→ `results/results_score_reg.csv`); score từ bộ phân loại học trên train với dữ liệu đầy đủ, chỉ đầu vào hồi quy đổi đầy đủ/17 chiều; SVM tạm dùng `SVC` trong file này, chuyển sang `models.build_svm_rbf` khi #20 merge
  two_stage.py            mô-đun mở rộng 2 tầng (tùy chọn)
notebooks/                01_preprocess, 02_eda, 02_reduce, 02c_compare_reduce, 03_naive_bayes, 03_logistic, 03b_balancing, 03c_derived_features, 03d_pred_vs_actual, 04_cluster, 05_score_reg ... 06_two_stage, mỗi notebook gọi hàm trong src/
results/
  results_<model>.csv     mỗi mô hình một file (tránh xung đột git); mỗi lần chạy 1 dòng (src/metrics.log_result): các trường định danh (kể cả `scenario`)
                          + `timestamp`, `params` (JSON), `train_<metric>`, `val_<metric>`;
                          cột mới tự được thêm
  figures/                hình cho báo cáo (7 hình EDA do src/eda.py sinh ra, xem mục "Vẽ lại hình EDA"; `default_rate_by_n_late.png` do `notebooks/02_eda.ipynb` sinh ra (mục 6, đặc trưng dẫn xuất); 10 hình PCA/FAMD `pca_*.png`, `famd_*.png` do `notebooks/02_reduce.ipynb` sinh ra; 3 hình `tsne_*.png` và bảng `results/reduce_compare.csv` do `notebooks/02c_compare_reduce.ipynb` sinh ra; 6 hình `cluster_*.png` do `notebooks/04_cluster.ipynb` sinh ra; `nb_mixed_validation_curve.png`, `nb_mixed_learning_curve.png` do `notebooks/03_naive_bayes.ipynb` sinh ra (`nb_validation_curve.png`, `nb_learning_curve.png` là bản GaussianNB cũ, báo cáo giữa kỳ còn dùng); `logistic_validation_curve.png`, `logistic_learning_curve.png` do `notebooks/03_logistic.ipynb` sinh ra; `balancing_pr_auc_f1.png`, `balancing_precision_recall.png` do `notebooks/03b_balancing.ipynb` sinh ra; `score_reg_r2_bar.png`, `score_reg_pred_vs_actual.png` do `notebooks/05_score_reg.ipynb` sinh ra; 4 hình `k1b_*.png` do `notebooks/03d_pred_vs_actual.ipynb` sinh ra; 2 hình `issue16_k3_33d_vs_29d_7-3.png`, `issue16_k3_per_seed_7-3.png` do `notebooks/03c_derived_features.ipynb` sinh ra; `svm_cv_heatmap.png` do `notebooks/03_svm_rbf.ipynb` sinh ra)
report/giua-ky/           báo cáo giữa kỳ LaTeX (XeLaTeX, chạy build.sh), main.pdf
scripts/ablation_clean.py so sánh cách làm sạch (#56): `python -m scripts.ablation_clean` -> `results/ablation_clean_7-3.csv`
scripts/ablation_preprocess.py so sánh cách tiền xử lý (#57): `python -m scripts.ablation_preprocess` -> `results/ablation_preprocess_7-3.csv`
scripts/ablation_nb.py    so sánh GaussianNB với MixedNB (#59): `python -m scripts.ablation_nb` -> `results/ablation_nb_7-3.csv`
scripts/nb_brier.py       vì sao Brier của MixedNB kém (#59): `python -m scripts.nb_brier` -> `results/nb_brier_7-3.csv`
scripts/ablation_smotenc.py so sánh SMOTENC trước/sau khi sửa (#58): `python -m scripts.ablation_smotenc` -> `results/ablation_smotenc_7-3.csv`
scripts/check_famd_axes.py kiểm chứng trục MARRIAGE–AGE khi đổi cách mã hóa cột phân loại (#60), chỉ in bảng
scripts/create_issues.sh  tạo label, milestone và issue trên GitHub
tests/                    pytest cho hàm dùng chung trong src/ (dữ liệu giả lập)
.github/workflows/        CI: chạy pytest mỗi lần push / pull request
```

Ghi chú về số mục:

- "mục 2.3, 2.4(a)/(b)/(c)" trong README này, `src/score_reg.py`,
  `src/metrics.py` (chỗ ghi 2.4(c)) và tiêu đề issue theo đánh số của **ĐỀ BÀI**.
- "mục 2.1, 2.2, 2.5, 4.x, 5, 6.x, 7.x" trong docstring của code và
  issue theo **KẾ HOẠCH** của nhóm (xem `docs/plan.md`).

## 4. Kịch bản thí nghiệm

Quy tắc chung: 5 seed {0,1,2,3,4}; chia có phân tầng theo nhãn; mọi bước
fit (scaler, PCA, FAMD, GMM, SMOTENC, dò siêu tham số) chỉ chạy trên train.
Kết quả báo cáo dạng trung bình ± độ lệch chuẩn qua 5 seed.

- **K1. Phân loại (2.4a):** 3 mô hình (NB, Logistic, SVM RBF)
  × 3 tỉ lệ train:validation (8:2, 7:3, 6:4)
  × 2 dạng dữ liệu: 52 chiều đầy đủ / 17 chiều PCA (nhãn trong CSV vẫn là `pca11`)
- **K1b. Dự đoán so với thực tế (2.4b)**, tỉ lệ 7:3:
  confusion matrix, ROC và PR chồng 3 mô hình, mỗi mô hình hai ngưỡng (mặc định và oof);
  calibration (reliability diagram), Brier score và ECE;
  phân tích nhóm false negative;
  kết luận mức phù hợp cho từng mô hình, giải thích bằng giả định
  của mô hình
- **K2. Tăng cường dữ liệu:** B0 không xử lý / B1 `class_weight` / B2 SMOTENC
  – tỉ lệ 7:3, 3 mô hình
- **K3. Đặc trưng dẫn xuất:** có (52 chiều) / không (48 chiều) – tỉ lệ 7:3
- **K4. Đối chứng FAMD** 17 chiều – tỉ lệ 7:3, 3 mô hình
- **K5. Hồi quy trên score (2.4c):** 2 score (Logistic, SVM) × Ridge, K-NN
  × 2 dạng dữ liệu × 3 tỉ lệ
- **K6. Phân cụm (2.3):** GMM (`reg_covar` 1e-2, `n_init` 5; chọn k ổn định giữa 5 seed: ARI trung bình >= 0,8,
  BIC trung bình nhỏ nhất, bỏ k = 2) và K-Means (chọn k theo silhouette) trên 17 thành phần PCA của train,
  k = 2..10; nhãn chỉ dùng để đánh giá cụm sau khi phân cụm
- **K7. Công bằng:** recall, FPR theo SEX và nhóm tuổi; có / không có SEX
- **K8. (Mở rộng)** mô-đun 2 tầng M1, M2, M4, M4' – tỉ lệ 7:3

> **Đang sửa theo nhận xét của thầy (#62).** Từ #56, `clean()` giữ đủ 30.000 dòng và tách EDUCATION. Từ #57, chỉ cột liên tục được chuẩn hóa (cột 0/1 giữ nguyên), mỗi `PAY_k` tách thành 3 cờ trạng thái (−2, −1, 0) và số tháng trễ, `LATE_TREND` tính trên số tháng trễ; dữ liệu có 52 chiều, PCA giữ 17.
> Từ #59, Naive Bayes là `MixedNB`; `03_naive_bayes` và dòng K1 trong `results/results_naive_bayes.csv` đã là số mới.
> Các notebook 02–05 khác, phần còn lại của `results/results_*.csv` và báo cáo giữa kỳ vẫn là số cũ (29.965 dòng, 33 chiều) cho tới khi chạy lại, nên chưa so NB với Logistic, SVM được (chạy K1 trước `03d` và `05`, vì hai notebook này đọc tham số K1 từ csv).
> Bản "trước" lưu ở `results/truoc_sua/`.

Dữ liệu 52 chiều = 48 chiều sau mã hóa + 4 đặc trưng dẫn xuất.
Cờ `use_derived` trong `configs/experiment.yaml` bật/tắt 4 đặc trưng này
(mặc định `true`; K3 ở tỉ lệ 7:3 chạy `false`).
48 chiều sau mã hóa gồm: `LIMIT_BAL`, `AGE`, `SEX` one-hot 2, `EDUCATION` one-hot 5,
`MARRIAGE` one-hot 3, `PAY_1..6` (mỗi tháng 3 cờ trạng thái + 1 số tháng trễ, tổng 24), `BILL_AMT1..6`, `PAY_AMT1..6`.

### Phân hoạch train/validation

`data/` bị gitignore nên **mỗi thành viên tự sinh lại** phân hoạch sau khi làm sạch
(`clean()`), để mọi người dùng cùng tập dòng. Cùng seed thì ra cùng phân hoạch:

```python
from src.preprocess import make_splits, save_splits, load_splits
splits = make_splits(y, cfg["seeds"], cfg["splits"])   # y đã qua clean()
save_splits(splits)                                     # data/splits/split_7-3_seed0.npz, ...
splits = load_splits(cfg["seeds"], cfg["splits"])       # đọc lại
```

Mỗi file `.npz` có `train_idx`, `val_idx` là **nhãn index** của `y` (không phải vị trí).

### Ghép kịch bản với notebook

Chạy từng kịch bản bằng notebook tương ứng trong `notebooks/`.
Hiện đã có `01_preprocess`, `02_eda`, `02_reduce` (PCA, FAMD), `02c_compare_reduce` (so sánh PCA–FAMD, t-SNE), `03_naive_bayes` (K1 cho Naive Bayes, #13), `03_logistic` (K1 cho Logistic, #14), `03_svm_rbf` (K1 cho SVM RBF, #20), `03b_balancing` (K2, #15), `03c_derived_features` (K3, #16; so sánh 33 vs 29 chiều cho NB và Logistic), `03d_pred_vs_actual` (K1b, #22; NB và Logistic, SVM chờ #20/#49), `04_cluster` và `05_score_reg` (K5, #23); các notebook còn lại **CHƯA ĐƯỢC TẠO**.
Tên `01_preprocess` và `06_two_stage` lấy từ kế hoạch; tên `02_eda`, `02_reduce`, `02c_compare_reduce`,
`03_classify`, `04_cluster` là tên đề xuất, nhóm chốt lại
(`02_reduce` đang trùng số với `02_eda`).

| Notebook | Nội dung |
| --- | --- |
| `01_preprocess` | làm sạch, thống kê kích thước/tỉ lệ vỡ nợ của các tập chia (mục 6), đặc trưng dẫn xuất |
| `02_eda` | EDA: thống kê từng trường, tương quan, 7 hình trong `results/figures/`, thống kê 4 đặc trưng dẫn xuất (mục 6, thêm hình `default_rate_by_n_late.png`) |
| `02_reduce` | PCA, FAMD (xong, 10 hình `pca_*`, `famd_*`) |
| `02c_compare_reduce` | #12: bảng so sánh PCA–FAMD tại 11 thành phần (`results/reduce_compare.csv`), t-SNE 2 chiều chỉ để nhìn (3 hình `tsne_*`) |
| `03_naive_bayes` | K1 riêng cho Naive Bayes (30 lượt, #13, `thr_source="oof"` từ #22): bảng mean ± std, overfit, validation/learning curve, calibration; **tách biệt** với `03_classify` chung |
| `03_logistic` | K1 riêng cho Logistic Regression (30 lượt, #14, `thr_source="oof"`): bảng mean ± std, C/penalty được chọn, kiểm tra hội tụ, overfit, validation curve theo C (L1 vs L2), learning curve, so với NB |
| `03_svm_rbf` | K1 riêng cho SVM RBF (30 lượt, #20, thr_source="oof"): dò C, gamma trên mẫu con 10.000, bảng mean ± std, C/gamma được chọn, overfit, nhiệt đồ CV, so với NB và Logistic; bỏ learning curve vì chi phí O(n²) |
| `03_classify` | K1, K2, K3, K4, K7 |
| `03c_derived_features` | K3 (#16), NB + Logistic, 33 vs 29 chiều |
| `03d_pred_vs_actual` | K1b (#22, mục 2.4b), 7:3 dạng 33 chiều: NB + Logistic (SVM chờ #20/#49); fit lại mô hình tốt nhất của K1 và đối chiếu PR-AUC với CSV, confusion matrix, ROC/PR, calibration (ECE, Brier), phân tích false negative theo PAY_1; 4 hình `k1b_*` |
| `03b_balancing` | K2 (#15): B0/B1/B2 ở 7:3 × 5 seed, Logistic (B0/B1/B2) và Naive Bayes (B0/B2; B1 không áp dụng), SVM chưa có (chờ chạy K2 cho SVM). Số mẫu trước/sau SMOTENC, bảng mean ± std, 2 hình `balancing_*`; kết luận: giữ **B0** (không B nào vượt rõ B0 về PR-AUC (hòa ở Logistic 33 chiều, chọn B0 vì đơn giản và nhanh hơn)) |
| `04_cluster` | K6 (xong, 6 hình `cluster_*`; lưu mô hình vào `data/models/`) |
| `05_score_reg` | K5 (xong, #23): đọc `results/results_score_reg.csv` (120 lượt; chạy lại bằng `run_score_regression`, khoảng 20 phút), bảng mean ± std, 2 hình `score_reg_*`, fit lại 1 cấu hình (7:3, seed 0) để vẽ predicted-vs-actual, đối chiếu bảng dự kiến plan 4.5 |
| `06_two_stage` | K8 |

### Chạy K1 cho một mô hình

Dùng `src.models.run_classification` (xem docstring); ví dụ NB, xem `notebooks/03_naive_bayes.ipynb`, Logistic xem `notebooks/03_logistic.ipynb`:

```python
grid = prefix_grid(cfg["grids"]["naive_bayes"])
run_classification("naive_bayes", build_naive_bayes, grid, cfg, df, splits)   # K1, 30 lượt, ghi results/results_naive_bayes.csv
run_classification("logistic", build_logistic, prefix_grid(cfg["grids"]["logistic"]), cfg, df, splits, thr_source="oof")   # ghi results/results_logistic.csv
```

Gộp mọi file để phân tích: `from src.metrics import load_results; res = load_results()` (đọc `results/results*.csv`).
Ví dụ B2 (SMOTENC trong pipeline, chỉ fit trên train):
`run_classification("logistic", build_logistic, grid, cfg, df, splits, balancing="B2_smotenc", sampler=make_smotenc)`.

B0/B1/B2 đã có hàm bọc sẵn: `run_balancing("logistic", build_logistic, grid, cfg, df, splits)` (ghi `results/results_balancing.csv`, scenario `K2`, `thr_source="oof"`, có cả B0 để so cùng điều kiện).

`replace=True` (mặc định) xóa dòng cũ cùng khóa (model, ratio, data_form, balancing, derived, seed, scenario) trước khi ghi nên chạy lại không bị trùng.

### Chạy notebook

Kernel của Jupyter có thư mục làm việc là `notebooks/`, nên chạy
`jupyter notebook` từ thư mục gốc repo là **KHÔNG** đủ để import `src`.

**Cách 1** – mọi notebook trong `notebooks/` phải có ô đầu tiên, đặt trước
mọi dòng `from src... import ...`:

```python
import sys; sys.path.append("..")
```

**Cách 2** – chạy Jupyter với `PYTHONPATH` trỏ tới thư mục gốc repo:

Bash (Linux/macOS):

```bash
PYTHONPATH=<thư mục gốc repo> jupyter notebook
```

PowerShell (Windows):

```powershell
$env:PYTHONPATH="<thư mục gốc repo>"; jupyter notebook
```

cmd (Windows):

```bat
set "PYTHONPATH=<thư mục gốc repo>" && jupyter notebook
```

Đường dẫn dữ liệu và cấu hình vẫn đúng ở cả hai cách, vì `src/config.py`
tính `ROOT` từ `__file__`.

### Vẽ lại hình EDA

Cần có dữ liệu trong `data/raw/` (mục 1). Từ thư mục gốc repo:

```bash
python -c "from src.data import load_raw; from src.preprocess import clean; from src.eda import make_all_figures; make_all_figures(clean(load_raw()))"
```

Hoặc chạy lại `notebooks/02_eda.ipynb`. Hình ghi đè vào `results/figures/`.

## 5. Biên dịch báo cáo giữa kỳ

Mã nguồn LaTeX ở `report/giua-ky/` (`main.tex`, `sections/*.tex`, `refs.bib`); bản PDF dựng sẵn là `report/giua-ky/main.pdf`.

- Cần XeLaTeX (MiKTeX hoặc TeX Live) và `bibtex`.
- Chạy: `bash report/giua-ky/build.sh` (xelatex → bibtex → xelatex ×2). Script dùng `xelatex`/`bibtex` trong PATH; nếu không có thì dùng thư mục trong biến môi trường `MIKTEX_BIN` (thư mục chứa `xelatex.exe`, vd. `export MIKTEX_BIN=/c/Users/<tên>/AppData/Local/Programs/MiKTeX/miktex/bin/x64`), không đặt thì báo lỗi (chỉ truyền `--enable-installer` khi là MiKTeX).
- Định dạng: Times New Roman 13pt (gói `fontsize`), giãn dòng 1,3, A4; phần nội dung (mục 1 đến Kết luận) dài khoảng 40 trang (tổng 46 trang kể cả bìa, mục lục, tài liệu tham khảo).
- Hình đọc từ `results/figures/`.

## 6. Script tạo issue

`scripts/create_issues.sh` tạo label, milestone và 30 issue trên GitHub.

- Cần GitHub CLI `gh` và đã đăng nhập (`gh auth login`).
- Chạy từ thư mục gốc của repo:

  ```bash
  bash scripts/create_issues.sh
  ```

- Chạy lại an toàn: label đã có thì được cập nhật (`gh label create --force`);
  milestone và issue đã có (trùng tên) thì bỏ qua.

## 7. Chạy test

```bash
pip install -r requirements.txt    # đã gồm pytest
pytest -q
```

CI (`.github/workflows/test.yml`) tự chạy `pytest -q` trên mỗi push và pull request.

Quy ước: mỗi PR thêm hàm dùng chung vào `src/` phải thêm test tương ứng trong `tests/`,
dùng **dữ liệu giả lập** (tự sinh trong test, không đọc `data/`, **không bao giờ** dùng dữ liệu thật).
