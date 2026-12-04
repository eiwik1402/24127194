# Giới thiệu

Cuốn book này trình bày đồ án **Tiền xử lý dữ liệu** (CSC14004). Với mỗi loại dữ liệu, quá trình gồm ba bước:

1. **EDA:** phân tích thống kê để hiểu dữ liệu và rút ra các quyết định tiền xử lý.
2. **Tiền xử lý:** cài đặt nhiều kỹ thuật cho mỗi bước, đo tác động bằng số liệu và chọn cấu hình.
3. **Báo cáo:** đặt các kỹ thuật cạnh nhau để so sánh và thảo luận ([Báo cáo](report.md)).

Mỗi kỹ thuật trong notebook có lý thuyết (markdown), cài đặt (code), kết quả lưu trong biến Python và nhận xét. Seed cố định là `RANDOM_STATE = 42`, mức ý nghĩa là $\alpha = 0.05$. Chạy các notebook theo thứ tự 01 → 04 sẽ tái tạo toàn bộ hình và dữ liệu đã xử lý.

## Phần (a) – Dữ liệu bảng: CrimeCast

**Dữ liệu.** [CrimeCast](https://www.kaggle.com/competitions/crime-cast-forecasting-crime-categories) gồm **20000 bản ghi, 22 thuộc tính** (9 số, 13 phân loại/chuỗi) mô tả các vụ phạm tội ở Los Angeles. Nhãn là `Crime_Category` (6 lớp, tỉ lệ lớp lớn nhất / nhỏ nhất ≈ 65). Tập dữ liệu thỏa yêu cầu của đề: ≥ 10 thuộc tính, ≥ 10000 bản ghi, có cả thuộc tính số lẫn phân loại, và nhiều cột thiếu trên 5%.

**[01 – EDA](01_EDA_tabular.ipynb).** (1) Kiểm tra phân phối từng thuộc tính số; (2) tương quan đa biến (Pearson, Spearman, Cramér's V, η, VIF); (3) giá trị thiếu (missingno, Little's MCAR test, phân loại cơ chế thiếu).

**[02 – Tiền xử lý](02_preprocessing_tabular.ipynb).** Làm sạch → điền khuyết → ngoại lai → chuẩn hóa → mã hóa → chọn đặc trưng → xử lý mất cân bằng lớp.

- **Chống rò rỉ:** dữ liệu được chia train/test 80/20 (*stratified* theo nhãn) ngay sau khi đọc, trước mọi bước có fit tham số.
- **Fit trên train:** mọi phép biến đổi có tham số (danh sách mã MO, imputer, bộ phát hiện ngoại lai, scaler, encoder, tập đặc trưng) được fit trên train (16000 dòng) rồi chỉ `transform` sang test.
- **So sánh:** mọi phân tích so sánh chạy trên train, bằng CV 5-fold; bước chọn đặc trưng được đặt bên trong từng fold.
- **Test:** tập test (4000 dòng) chỉ dùng một lần ở cuối. Vì vậy số liệu ở notebook 02 khác đôi chút so với thống kê trên toàn bộ 20000 dòng ở notebook 01.

## Phần (b) – Dữ liệu ảnh: Weather

**Dữ liệu.** [Weather Dataset](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) gồm **6862 ảnh, 11 lớp** thời tiết (imbalance ratio = 5), không có ảnh lỗi. Kích thước ảnh rất khác nhau, từ 117×91 đến 4863×3174 (trung vị 400×280). Về chế độ màu: 6688 ảnh RGB, 88 ảnh xám (`L`), 84 ảnh `RGBA` và 2 ảnh `P`.

**[03 – EDA](03_EDA_image.ipynb).** (1) Phân phối pixel theo kênh màu; (2) mất cân bằng lớp; (3) ảnh trùng lặp bằng pHash; (4) độ sáng và độ tương phản theo lớp. Notebook tự tải ảnh từ Kaggle nếu chưa có (xem README).

**[04 – Tiền xử lý](04_preprocessing_image.ipynb).** Resize → không gian màu → chuẩn hóa → augmentation → PCA → phát hiện cạnh → kiểm tra độ ổn định → pipeline cuối.

- **Chia tập:** 482 ảnh trùng hoặc gần trùng (pHash) được loại **trước** khi chia, còn **6380 ảnh**. Phần còn lại được chia *stratified* thành train 4083 / val 1021 / test 1276 (64/16/20%), nên cùng một ảnh không thể nằm ở hai tập.
- **Đọc ảnh:** mỗi ảnh được đọc một lần, chuyển RGB và resize về $128\times128$; các kích thước nhỏ hơn được sinh từ bản này.
- **Ablation study:**
  - Mọi kỹ thuật được đánh giá bằng cùng một bộ phân loại trên vector pixel: PCA 100 thành phần (fit trên train) → Logistic Regression (`class_weight='balanced'`) và k-NN ($k = 5$).
  - Baseline là $32\times32$, RGB, Min-Max $[0,1]$, không augmentation. Mỗi thí nghiệm chỉ đổi **một** yếu tố, so sánh trên val. Mức ngẫu nhiên của F1-macro là $1/11 \approx 0.091$.
- **Ổn định:** mỗi lựa chọn được kiểm tra lại qua 5 lần chia train/val bằng kiểm định t cặp.
- **Test:** mọi thống kê chuẩn hóa và PCA chỉ fit trên train. Tập test chỉ dùng một lần ở cuối.

## Kết quả chính

| | CrimeCast (Random Forest) | Weather (PCA + LR / k-NN) |
|---|---|---|
| Phát hiện quan trọng từ EDA | Tọa độ (0, 0) tạo tương quan giả; `Part 1-2`, `Status` rò rỉ nhãn; thiếu dữ liệu không MCAR | 7.02% ảnh trùng; màu, độ sáng, độ tương phản khác biệt có ý nghĩa giữa các lớp |
| Pipeline | kNN(10) → cờ ngoại lai → RobustScaler → Ordinal → top-50 ANOVA+χ² → class weight | Loại trùng → 32 px, RGB, Min-Max (mặc định; không lựa chọn nào tốt hơn có ý nghĩa qua 5 lần chia) |
| F1-macro trên test | 0.632 → **0.691** | LR 0.495, k-NN 0.388 |
