# Giới thiệu

Cuốn book này trình bày đồ án **Tiền xử lý dữ liệu** (CSC14004): phân tích thống kê, thiết kế pipeline tiền xử lý và đánh giá định lượng tác động của từng kỹ thuật trên hai loại dữ liệu.

| Phần | Tập dữ liệu | Bài toán |
|---|---|---|
| (a) Bảng | [CrimeCast](https://www.kaggle.com/competitions/crime-cast-forecasting-crime-categories) – 20000 bản ghi, 22 thuộc tính | Phân loại `Crime_Category` (6 lớp, IR ≈ 65) |
| (b) Ảnh | [Weather Dataset](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) – 6862 ảnh | Phân loại thời tiết (11 lớp, IR = 5) |

**Cấu trúc.** Mỗi phần gồm một notebook EDA ([01](01_EDA_tabular.ipynb), [03](03_EDA_image.ipynb)) và một notebook tiền xử lý ([02](02_preprocessing_tabular.ipynb), [04](04_preprocessing_image.ipynb)). Mỗi kỹ thuật có lý thuyết, code và nhận xét. [Báo cáo](report.md) so sánh các kỹ thuật và thảo luận kết quả.

**Nguyên tắc.** Train/test được chia trước mọi bước fit, và tập test chỉ dùng một lần. Mọi so sánh trên train đều dùng CV hoặc nhiều lần chia. Seed cố định là `RANDOM_STATE = 42` và mức ý nghĩa là $\alpha = 0.05$. Chạy các notebook theo thứ tự 01 → 04 sẽ tái tạo toàn bộ kết quả.

| Kết quả trên test | CrimeCast (Random Forest) | Weather (PCA + LR / k-NN) |
|---|---|---|
| Pipeline | kNN(10) → cờ ngoại lai → RobustScaler → Ordinal → top-50 ANOVA+χ² → class weight | Loại trùng → 32 px, RGB, Min-Max (mặc định; không lựa chọn nào tốt hơn có ý nghĩa qua 5 lần chia) |
| F1-macro | 0.632 → **0.691** | LR 0.495, k-NN 0.388 |
