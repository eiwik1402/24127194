# Báo cáo: phân tích so sánh và thảo luận

Chi tiết cài đặt, kiểm định và nhận xét từng bước nằm trong 4 notebook. Báo cáo này chỉ đặt các kỹ thuật **cạnh nhau** để so sánh, rồi thảo luận các kết luận xuyên suốt. Mọi con số lấy từ output của notebook (tên biến trong ngoặc `...`); mức ý nghĩa $\alpha = 0.05$.

**Thiết lập đánh giá.**

| | CrimeCast (bảng) | Weather (ảnh) |
|---|---|---|
| Dữ liệu sau làm sạch | 20000 dòng, 6 lớp, IR ≈ 65 | 6380 ảnh (đã loại 482 ảnh trùng pHash), 11 lớp, IR = 5 |
| Chia tập | train 16000 / test 4000 (stratified) | train 4083 / val 1021 / test 1276 (stratified) |
| Thước đo so sánh | CV F1-macro 5-fold (Random Forest) trên train | F1-macro trên val (PCA-100 → LR / k-NN) |
| Tập test | dùng một lần ở bước cuối | dùng một lần ở bước cuối |

---

## Chương 1. Phân tích so sánh

### 1.1. Dữ liệu bảng – CrimeCast

#### Điền khuyết (10% MCAR nhân tạo, 3 seed)

| Chiến lược | RMSE Lat | RMSE Lon | RMSE Age | **NRMSE TB** | Std giữa seed |
|---|---|---|---|---|---|
| **kNN (k=10)** | 0.079 | **0.063** | 16.11 | **0.896** | 0.009 |
| kNN (k=5) | **0.078** | 0.064 | 16.92 | 0.925 | 0.011 |
| MICE | 0.094 | 0.083 | **15.52** | 0.938 | 0.011 |
| kNN (k=3) | 0.079 | 0.066 | 17.71 | 0.961 | 0.014 |
| Mean / Median / Mode | 0.113 / 0.114 / 0.116 | 0.107 / 0.112 / 0.138 | 15.69 / 15.94 / 19.22 | 1.023 / 1.042 / 1.142 | ≤ 0.036 |

![NRMSE theo thuộc tính và chiến lược](results/tabular/imputation_nrmse.png)

- k-NN thắng nhờ tọa độ (RMSE Lon −41% so với Mean); MICE chỉ hơn ở các cột gần như không dự đoán được (NRMSE ≈ 1).
- KS giá trị điền vs thật (`Victim_Age`): kNN(10) p = 6.5e-31 ≫ Median p = 2.7e-95 → k-NN méo phân phối ít nhất. **Chọn kNN (k = 10).**

#### Phát hiện ngoại lai (6 thuộc tính số, train)

| Phương pháp | Tỉ lệ | # cột KS bác bỏ sau khi loại (/6) | Tỉ lệ ở Fraud | χ² ngoại lai ⟂ lớp |
|---|---|---|---|---|
| IQR | 21.62% | 5 | **66.9%** | p ≈ 0 |
| Z-score (> 3) | 3.46% | 1 | – | – |
| IForest c = 0.01 / 0.05 / 0.1 | 1.0 / 5.0 / 10.0% | 0 / 1 / 6 | 20.8% (c = 0.05) | p = 3.0e-171 |
| LOF k = 10 / 20 / 50 | 0.56 / 0.59 / 0.38% | 0 / 0 / 0 | 2.1% (k = 20) | p = 2.3e-31 |
| DBSCAN | 6.46% | 1 | 41.0% | p ≈ 0 |

![Tỉ lệ phát hiện và Jaccard giữa các phương pháp](results/tabular/outlier_rates_jaccard.png)

- Càng gắn cờ nhiều, phân phối càng méo; ngoại lai phụ thuộc mạnh vào lớp → **không xóa dòng**, thêm cờ `is_outlier` = IForest(0.05) ∪ LOF(20) (train 5.27%, test 5.32%).

#### Chuẩn hóa

| Scaler | Levene W giữa thuộc tính | Var max/min | Levene giữa lớp, `Longitude` (p) | Skew `log_report_delay` |
|---|---|---|---|---|
| Raw | 32000 | 1.4e7 | 1.4e-05 | 2.28 |
| MinMax | 1397 | 3.51 | 1.4e-05 | 2.28 |
| **Z-score** | **167** | **1.00** | 1.4e-05 | 2.28 |
| Robust | 321 | 3.66 | 1.4e-05 | 2.28 |
| Quantile-uniform | 837 | 1.82 | 1.6e-04 | ≈ 0 |
| Quantile-normal | 4992 | 9.24 | **0.138** | ≈ 0 |

![Violin plot sau các phép chuẩn hóa](results/tabular/scaling_violin.png)

- Bốn scaler affine cho p Levene giữa lớp **giống hệt dữ liệu thô** và không đổi độ lệch; chỉ Quantile thay đổi hình dạng. **Chọn RobustScaler** (dữ liệu không chuẩn, giữ ngoại lai).

#### Mã hóa biến phân loại

| Encoder | # đặc trưng | VIF max | # VIF > 10 | **CV F1-macro** |
|---|---|---|---|---|
| **Ordinal** | 38 | **8.9** | **1** | **0.680 ± 0.023** |
| Frequency | 38 | 36.5 | 2 | 0.678 ± 0.028 |
| Binary | 98 | 924 | 9 | 0.666 ± 0.018 |
| One-Hot | 220 | 946 | 9 | 0.660 ± 0.022 |
| Target (cross-fit) | 73 | 6.6e9 | 40 | 0.642 ± 0.016 |
| *Target (naive, rò rỉ)* | – | – | – | *0.459 vs 0.415 cross-fit (tập con)* |

- Chênh F1 giữa Ordinal/Frequency/Binary/One-Hot ≤ 0.02 ≈ 1 std CV; Target thua rõ và gây đa cộng tuyến cực lớn. **Chọn Ordinal.**

#### Lựa chọn đặc trưng (CV F1-macro theo số đặc trưng k)

| k | ANOVA+χ² | MI | RF | GB |
|---|---|---|---|---|
| 10 | 0.431 | **0.571** | 0.532 | 0.550 |
| 20 | 0.580 | 0.653 | 0.648 | **0.683** |
| 50 | **0.697** | 0.674 | 0.667 | 0.677 |
| 220 (tất cả) | 0.660 | 0.664 | 0.669 | 0.677 |

RFECV: 176 đặc trưng, F1 = 0.669. PCA + RF: tốt nhất 0.531 (k = 10).

![F1 theo số đặc trưng và RFECV](results/tabular/fs_f1_vs_k.png)

- **Chọn top-50 ANOVA+χ²** (+0.037 so với dùng tất cả). GB tốt nhất khi cần tập gọn (k = 20).

#### [Nâng cao] Mất cân bằng lớp (test 4000 dòng, chưa tái cân bằng)

| Phương pháp | Precision | Recall | **F1-macro** | AUC | Recall `Other Crimes` |
|---|---|---|---|---|---|
| Không resample | **0.850** | 0.603 | 0.632 | **0.971** | 0.028 |
| **class_weight** | 0.680 | 0.703 | **0.691** | 0.969 | 0.306 |
| SMOTE | 0.681 | 0.700 | 0.689 | 0.967 | 0.333 |
| ADASYN | 0.674 | 0.685 | 0.678 | 0.962 | 0.278 |
| RUS | 0.568 | **0.728** | 0.593 | 0.950 | **0.583** |

![Chỉ số macro và recall theo lớp](results/tabular/imbalance_metrics.png)

### 1.2. Dữ liệu ảnh – Weather

#### Kích thước ảnh

| Kích thước | SSIM | PSNR (dB) | LR F1 | kNN F1 | Thời gian (s) |
|---|---|---|---|---|---|
| 16 | 0.571 | 22.9 | 0.508 | **0.414** | 1.2 |
| 32 (baseline) | 0.633 | 24.9 | 0.501 | 0.404 | 1.2 |
| 64 | 0.759 | 27.7 | **0.509** | 0.399 | 2.9 |
| 128 | **0.907** | **32.0** | 0.508 | 0.403 | 18.3 |

![SSIM và PSNR theo kích thước](results/image/resize_ssim_psnr.png)

- SSIM tăng 0.57 → 0.91 nhưng F1 chỉ dao động 0.501–0.509 (sai số val ≈ ±0.016).

#### Không gian màu

| Không gian | EV(50) | LR F1 | kNN F1 |
|---|---|---|---|
| RGB | 0.834 | 0.501 | 0.404 |
| Gray | **0.839** | 0.316 (**−0.19**) | 0.242 |
| HSV | 0.771 | 0.502 | **0.473** |
| **LAB** | 0.830 | **0.514** | 0.409 |
| YCrCb | 0.831 | **0.514** | 0.411 |

![Explained variance và F1 theo không gian màu](results/image/colorspace_ev_f1.png)

#### Chuẩn hóa

| Phương pháp | LR F1 | kNN F1 | KS hình dạng (p, R/G/B) |
|---|---|---|---|
| Min-Max [0, 1] | 0.501 | 0.404 | 0.75 / 0.64 / 0.69 |
| Min-Max [−1, 1] | 0.500 | 0.404 | như trên |
| Z-score toàn tập | 0.500 | 0.404 | như trên |
| **Z-score theo kênh** | **0.502** | 0.410 | như trên |
| *Z-score theo từng ảnh* | 0.476 | **0.471** | – |

KS thô (trước vs sau): D ≈ 0.99, p = 0 với cả 4 phương pháp; train vs test sau chuẩn hóa: D ≤ 0.018.

![KDE pixel trước và sau chuẩn hóa](results/image/normalization_kde.png)

#### Augmentation

| Thước đo | Giá trị |
|---|---|
| k-NN phân biệt gốc / augment | accuracy 0.515 (ngẫu nhiên 0.5) |
| KS độ sáng / độ tương phản | p = 0.98 / p = 0.008 (D = 0.074) |
| F1 LR: gốc → ×2 → ×3 | 0.501 → 0.507 → **0.513** |
| F1 k-NN: gốc → ×2 → ×3 | 0.404 → 0.385 → 0.412 |

![t-SNE tập gốc và tập augment](results/image/augmentation_tsne.png)

#### [Nâng cao] PCA và phát hiện cạnh

| PCA (64 px, 12288 chiều) | 90% | 95% | 99% |
|---|---|---|---|
| Số thành phần | 164 | 456 | 1435 |

Silhouette theo lớp: PCA-2D −0.129, PCA-50D −0.036, t-SNE −0.096.

![PCA và t-SNE 2D theo lớp](results/image/pca_tsne_2d.png)

| Cấu hình cạnh | ρ TB | F (ANOVA) | **η²** | Kruskal H |
|---|---|---|---|---|
| Sobel 5×5, T = 600 | 0.438 | 794.0 | **0.609** | 3127 |
| Canny 50/150 | 0.169 | 750.2 | 0.596 | 3113 |
| Prewitt, T = 60 | 0.298 | 690.4 | 0.575 | 3187 |
| Canny 100/200 | 0.129 | 637.1 | 0.556 | 3121 |
| Sobel 3×3, T = 100 | 0.248 | 631.6 | 0.554 | 3167 |
| Prewitt, T = 120 | 0.138 | 478.2 | 0.484 | 3018 |

LR chỉ trên 6 edge density: F1 = 0.341 (ngẫu nhiên 0.091).

![Edge density theo lớp](results/image/edge_density_box.png)

#### Tổng hợp ablation và kết quả test

![ΔF1 so với baseline của từng kỹ thuật](results/image/ablation_summary.png)

| Test (1276 ảnh) | LR acc | LR F1 | kNN acc | kNN F1 |
|---|---|---|---|---|
| Baseline (32 px, RGB, Min-Max, không aug) | 0.512 | 0.495 | 0.428 | 0.388 |
| **Pipeline cuối** (128 px, LAB, Z-score theo kênh, aug ×3) | **0.532** | **0.514** | **0.460** | **0.428** |

---

## Chương 2. Thảo luận

### 2.1. Kỹ thuật nào thật sự tạo khác biệt?

| Kết luận | Bằng chứng | Hệ quả |
|---|---|---|
| Ít quyết định có tác động lớn, phần lớn nằm trong sai số | Ảnh: chỉ Gray (−0.19 F1) vượt xa sai số ±0.016; bảng: 4/5 encoder chênh ≤ 1 std CV | Báo cáo kèm độ lệch chuẩn; không chọn theo chênh lệch nhỏ |
| Làm sạch và chống rò rỉ quan trọng hơn chọn thuật toán | Bỏ `Part 1-2`, `Status`: F1 0.783 → 0.691; Target naive cao giả 0.044 | Mọi bước có fit nằm trong `Pipeline`, fit trên train |
| Xử lý mất cân bằng thay đổi *ngưỡng*, không thay đổi *xếp hạng* | AUC 0.950–0.971 gần như không đổi, F1-macro 0.593–0.691 | Phải đọc precision/recall/F1, không chỉ AUC |

### 2.2. p-value lớn mẫu và cỡ hiệu ứng

| Trường hợp | p-value | Cỡ hiệu ứng | Diễn giải |
|---|---|---|---|
| Train vs test pixel (KS, kênh R) | 0.002 | D = 0.018 | Có ý nghĩa thống kê, không có ý nghĩa thực tế |
| KS "thô" trước/sau chuẩn hóa ảnh | 0 | D ≈ 0.99 | Tầm thường: chỉ do đổi thang đo |
| Edge density giữa 11 lớp | ≈ 0 | η² = 0.48–0.61 | Hiệu ứng thật, rất lớn |
| Ngoại lai ⟂ lớp (IQR) | ≈ 0 | Fraud 66.9% vs Other Crimes 12.6% | Ngoại lai mang thông tin nhãn |

Với n hàng chục nghìn, gần như mọi kiểm định đều bác bỏ $H_0$; quyết định dựa trên D, η², tỉ lệ và F1.

### 2.3. Tiền xử lý tương tác với mô hình

| Kỹ thuật | Tác động lên LR / RF | Tác động lên k-NN | Lý do |
|---|---|---|---|
| HSV | +0.001 | **+0.069** | Euclid trong HSV tách màu khỏi độ sáng |
| Chuẩn hóa từng ảnh | **−0.026** | **+0.068** | Xóa độ sáng: mất tín hiệu với LR, bớt lấn át cấu trúc với k-NN |
| Augmentation ×2 | +0.006 | −0.019 | Bản sao cùng ảnh chiếm chỗ láng giềng |
| Scaler affine (bảng) | không đổi với cây | – | Cây bất biến với biến đổi đơn điệu |

Không có "pipeline tốt nhất" tách rời khỏi mô hình.

### 2.4. Hạn chế và hướng mở rộng

| Hạn chế | Bằng chứng | Hướng mở rộng |
|---|---|---|
| Trần của pixel + mô hình tuyến tính | Silhouette âm mọi biểu diễn; F1 ≈ 0.5 | Ghép edge density (F1 riêng 0.341) / HOG với màu; CNN trên `weather_128.npz` |
| Một lần chia val; CV trên tập con 8000 dòng | Std F1 ≈ 0.02–0.03 | Lặp nhiều seed, k-fold đầy đủ |
| Lớp hiếm có ít mẫu test | `Other Crimes`: 36 mẫu, mỗi mẫu ≈ 2.8 điểm recall | Báo cáo khoảng tin cậy |
| Thí nghiệm điền khuyết giả định MCAR | Little's test bác bỏ MCAR (χ² = 13747.9) | Mô phỏng MAR theo cơ chế thật |
| Resize vuông làm méo ảnh | Kích thước gốc 117×91 → 4863×3174 | So sánh center-crop / padding |
