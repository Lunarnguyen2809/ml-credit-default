# Báo cáo tổng hợp kết quả chạy thực nghiệm (`ml-credit-default`)

> **Lưu ý về phiên bản dữ liệu & trạng thái đồng bộ:**
> * Các kết quả cũ (bản giữa kỳ) chạy trên `29.965` dòng (`clean()` loại 35 dòng trùng) và `33` chiều (`29` chiều khi bỏ 4 đặc trưng dẫn xuất).
> * Đợt sửa sau giữa kỳ (#56–#59): giữ đủ `30.000` dòng, tách `EDUCATION`, chuẩn hóa riêng cột liên tục, tách `PAY_k` thành trạng thái + số tháng trễ (`52` chiều, PCA giữ `17`), sửa `SMOTENC`, và chuyển Naive Bayes sang `MixedNB`.

---

## 1. Dữ liệu & Tiền xử lý (`02_eda.ipynb`)
* **Dữ liệu sau làm sạch (bản giữa kỳ):** `29.965` dòng, `24` cột (loại `35` bản ghi trùng hoàn toàn; gộp mã `EDUCATION` `0, 5, 6 → 4` và `MARRIAGE` `0 → 3`).
* **Phân phối nhãn:** `23.335` mẫu không vỡ nợ (`77,87%`) và `6.630` mẫu vỡ nợ (`22,13%`), tỉ lệ xấp xỉ `3,5 : 1`.
* **Đặc trưng tiền tệ:** Độ lệch phải rất nặng (`PAY_AMT` skew `10,64–30,44`; `BILL_AMT` skew `2,66–3,09`), `PAY_AMT = 0` chiếm `17,4%–23,8%`, `BILL_AMT` có giá trị âm (thấp nhất `-339.603` ở `BILL_AMT6`).
* **Tương quan nổi bật:** 6 cột `BILL_AMT` tương quan mạnh (`0,80–0,95`); `PAY_1` và `LIMIT_BAL` phân biệt vỡ nợ rõ nhất (tỉ lệ vỡ nợ ở `PAY_1 = 0` là `12,8%`, `PAY_1 = 1` là `34,0%`, `PAY_1 = 2` là `69,1%`; `LIMIT_BAL ≤ 50.000` vỡ nợ `31,8%` so với `13,3%` ở mức `300.000–500.000`).

---

## 2. Kết quả giảm chiều dữ liệu (`PCA` / `FAMD` / `t-SNE`)
* **Thiết lập:** Chia `7:3`, `seed = 0` (`20.975` train / `8.990` validation), giữ `k = 11` thành phần.
* **Notebook / dữ liệu:** `notebooks/02_reduce.ipynb`, `notebooks/02c_compare_reduce.ipynb`, `results/reduce_compare.csv`.

| Phương pháp | Đầu vào | `n_for_80%` | `n_for_90%` | Giữ thông tin (`k = 11`) | Thành phần 1 | Thành phần tách lớp nhất | `LogisticRegression` (val ROC-AUC / PR-AUC) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **PCA** | 33 chiều | 11 | 15 | `0,8180` (`81,80%`) | `PC1 = 28,11%` | `PC2` (`AUC = 0,7366`, `d = 0,924`) | `0,7428` / `0,4842` |
| **FAMD** | 30 chiều hỗn hợp (24 số + 3 category) | 11 | 16 | `0,8056` (`80,56%`) | `F1 = 30,83%` | `F2` (`AUC = 0,7373`, `d = 0,929`) | `0,7431` / `0,4847` |
| *Mốc gốc* | *33 chiều* | — | — | — | — | — | *`0,7498` / `0,4997`* |

* **Khối đặc trưng chi phối 3 thành phần đầu:**
  * `PCA`: `PC1` là `BILL_AMT` (`41,79%`), `PAY` (`29,35%`); `PC2` là `PAY_AMT` (`34,85%`), `PAY` (`33,23%`); `PC3` là `Hồ sơ` (`99,39%`).
  * `FAMD`: `F1` là `BILL_AMT` (`42,04%`), `PAY` (`29,31%`); `F2` là `PAY_AMT` (`34,82%`), `PAY` (`34,31%`); `F3` là `Dẫn xuất` (`51,88%`), `PAY` (`28,88%`).
* **Trực quan hóa `t-SNE`:** Chạy trên `5.000` điểm train (`seed = 0`), lưu `tsne_raw.png`, `tsne_pca.png`, `tsne_famd.png`; hai lớp vỡ nợ và không vỡ nợ còn chồng lấn nhiều.

---

## 3. So sánh K1 (33 chiều, tỉ lệ `7:3`)
* **Logistic Regression (`results_logistic.csv`, K1, `B0_none`, `derived=True`):** `val_pr_auc = 0,5065`, `val_roc_auc = 0,7566`.
* **Gaussian Naive Bayes (`results_naive_bayes.csv`, K1 cũ):** `val_pr_auc = 0,4959`.

---

## 4. Thí nghiệm đặc trưng dẫn xuất K3 (`33d` vs `29d`, tỉ lệ `7:3` × 5 seed)
* **Notebook:** `notebooks/03c_derived_features.ipynb` (Issue #16).
* **Biểu đồ:** `results/figures/issue16_k3_33d_vs_29d_7-3.png`, `results/figures/issue16_k3_per_seed_7-3.png`.

| Mô hình | `PR-AUC` (`33d`) | `PR-AUC` (`29d`) | Chênh lệch ($\Delta$) | Kiểm định (paired t-test) | `F1` lớp vỡ nợ (`29d → 33d`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gaussian Naive Bayes** | `0,4959` | `0,4906` | `+0,0052` (5/5 seed dương) | $p = 0,0003$ | `0,2237 → 0,3425` |
| **Logistic Regression** | `0,5065` | `0,5002` | `+0,0063` (5/5 seed dương) | $p = 0,0020$ | `0,3374 → 0,4045` |

---

## 5. Ablation Naive Bayes hỗn hợp (`MixedNB`, #59, tỉ lệ `7:3` × 5 seed)
* **Script / kết quả:** `python -m scripts.ablation_nb` → `results/ablation_nb_7-3.csv`.

| Chỉ số | `GaussianNB` | `MixedNB` | `MixedNB` (bỏ dẫn xuất) |
| :--- | :---: | :---: | :---: |
| **PR-AUC** | `0,502` | `0,514` (5/5 seed) | `0,516` |
| **F1 (ngưỡng oof)** | `0,522` | `0,535` (5/5 seed) | `0,535` |
| **ROC-AUC** | `0,760` | `0,757` | `0,758` |
| **Brier** | `0,160` | `0,174` | `0,164` |

* **Lưu ý:** Brier của `MixedNB` (`0,174`) xấu hơn đoán hằng số (`0,172`) → chỉ nên dùng Naive Bayes để xếp hạng, không dùng làm xác suất trực tiếp.