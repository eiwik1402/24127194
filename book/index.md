# Giới thiệu

Cuốn book này trình bày đồ án **Tiền xử lý dữ liệu** (môn Khai thác dữ liệu và ứng dụng, CSC14004): phân tích thống kê, thiết kế pipeline tiền xử lý và đánh giá định lượng tác động của từng kỹ thuật trên hai loại dữ liệu.

| Phần | Loại dữ liệu | Tập dữ liệu | Bài toán |
|---|---|---|---|
| (a) | Bảng | [CrimeCast: Forecasting Crime Categories](https://www.kaggle.com/competitions/crime-cast-forecasting-crime-categories) – 20000 bản ghi, 22 thuộc tính, nhiều cột thiếu trên 5% | Phân loại `Crime_Category` (6 lớp, mất cân bằng IR ≈ 65) |
| (b) | Ảnh | [Weather Dataset](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) – 6862 ảnh, 11 lớp | Phân loại loại thời tiết (IR = 5) |

## Cấu trúc cuốn book

| Chương | Nội dung | Kỹ thuật chính |
|---|---|---|
| [01 – EDA dữ liệu bảng](01_EDA_tabular.ipynb) | Phân phối, tương quan đa biến, giá trị thiếu | D'Agostino-Pearson, Pearson/Spearman, Cramér's V, η, VIF, missingno, Little's MCAR test |
| [02 – Tiền xử lý dữ liệu bảng](02_preprocessing_tabular.ipynb) | Pipeline hoàn chỉnh cho CrimeCast | Mean/Median/Mode/k-NN/MICE (RMSE), IQR/Z-score/IForest/LOF/DBSCAN (Jaccard, KS), 4 scaler (Levene), 5 encoder (VIF, CV F1), ANOVA/χ²/MI/RF/GB/RFECV/PCA/t-SNE, SMOTE/ADASYN/RUS |
| [03 – EDA dữ liệu ảnh](03_EDA_image.ipynb) | Thống kê mô tả tập ảnh | Histogram/KDE theo kênh, imbalance ratio, pHash, độ sáng/tương phản (Kruskal-Wallis) |
| [04 – Tiền xử lý dữ liệu ảnh](04_preprocessing_image.ipynb) | Pipeline và ablation study | Resize (SSIM, PSNR), 5 không gian màu (PCA EV), 4 chuẩn hóa (KS), augmentation (t-SNE), PCA scree, Sobel/Prewitt/Canny (ANOVA) |
| [Báo cáo](report.md) | Chương 1: phân tích so sánh; Chương 2: thảo luận | Bảng số liệu và biểu đồ tổng hợp từ 4 notebook |

Mỗi notebook tự chứa: nạp dữ liệu, lý thuyết và công thức (ô markdown), cài đặt (ô code), kết quả số lưu trong biến Python, và nhận xét sau từng kỹ thuật. Báo cáo đặt các kỹ thuật cạnh nhau để so sánh và thảo luận các kết luận xuyên suốt.

## Nguyên tắc chung

- **Chống rò rỉ dữ liệu:** chia train/test (stratified) trước mọi bước có fit tham số; ảnh trùng được loại trước khi chia; tập test chỉ dùng một lần ở cuối mỗi pipeline.
- **Tái sản xuất được:** mọi bước ngẫu nhiên dùng `RANDOM_STATE = 42`; chạy lại các notebook theo thứ tự 01 → 04 sẽ tạo lại toàn bộ hình và dữ liệu đã xử lý (hướng dẫn trong `README.md`).
- **Mức ý nghĩa** dùng chung $\alpha = 0.05$; với cỡ mẫu lớn, kết luận dựa trên cả độ lớn hiệu ứng chứ không chỉ p-value.
- **Thư viện:** numpy, pandas, scipy, matplotlib, seaborn, missingno, scikit-learn, imbalanced-learn, OpenCV, Pillow và kaggle (tải dữ liệu).

## Kết quả chính

| | CrimeCast | Weather |
|---|---|---|
| Phát hiện quan trọng từ EDA | Tọa độ (0, 0) tạo tương quan giả; `Part 1-2`, `Status` rò rỉ nhãn; thiếu dữ liệu không MCAR | 7.02% ảnh trùng; màu, độ sáng, tương phản khác biệt có ý nghĩa giữa các lớp |
| Pipeline chọn | kNN(10) → cờ ngoại lai → RobustScaler → Ordinal → top-50 ANOVA+χ² → class weight | Loại trùng → 128 px → LAB → Z-score theo kênh → augmentation ×3 |
| Hiệu năng trên test | F1-macro 0.632 → **0.691** (Random Forest) | F1-macro 0.495 → **0.514** (LR), 0.388 → **0.428** (k-NN) |
