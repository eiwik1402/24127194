# Giới thiệu

Cuốn sách này trình bày đồ án Tiền xử lý dữ liệu (CSC14004). Với mỗi loại dữ liệu, quá trình gồm ba bước:

1. **EDA:** phân tích thống kê để hiểu dữ liệu và rút ra các quyết định tiền xử lý.
2. **Tiền xử lý:** cài đặt nhiều kỹ thuật cho mỗi bước, đo tác động bằng số liệu và chọn cấu hình.
3. **Báo cáo:** đặt các kỹ thuật cạnh nhau để so sánh và thảo luận ([Chương 3](report.md)).

Mỗi kỹ thuật trong notebook có lý thuyết (markdown), cài đặt (ô mã), kết quả lưu trong biến Python và nhận xét. Hạt giống ngẫu nhiên cố định là `RANDOM_STATE = 42`, mức ý nghĩa là $\alpha = 0.05$. Chạy các notebook theo thứ tự từ 01 đến 04 sẽ tái tạo toàn bộ hình và dữ liệu đã xử lý.

## Chương 1 – Dữ liệu bảng: CrimeCast

**Dữ liệu.** [CrimeCast](https://www.kaggle.com/competitions/crime-cast-forecasting-crime-categories) gồm 20000 bản ghi, 22 thuộc tính (9 số, 13 phân loại/chuỗi) mô tả các vụ phạm tội ở Los Angeles. Nhãn là `Crime_Category` (6 lớp, tỉ lệ lớp lớn nhất / nhỏ nhất ≈ 65). Tập dữ liệu thỏa yêu cầu của đề: ≥ 10 thuộc tính, ≥ 10000 bản ghi, có cả thuộc tính số lẫn phân loại, và nhiều cột thiếu trên 5%.

**[01 – EDA](01_EDA_tabular.ipynb).** (1) Kiểm tra phân phối từng thuộc tính số; (2) tương quan đa biến (Pearson, Spearman, Cramér's V, η, VIF); (3) giá trị thiếu (missingno, kiểm định MCAR của Little, phân loại cơ chế thiếu).

**[02 – Tiền xử lý](02_preprocessing_tabular.ipynb).** Các bước lần lượt là làm sạch, điền khuyết, ngoại lai, chuẩn hóa, mã hóa, chọn đặc trưng và xử lý mất cân bằng lớp.

- **Chống rò rỉ:** dữ liệu được chia huấn luyện/kiểm tra 80/20 (*phân tầng* theo nhãn) ngay sau khi đọc, trước mọi bước có khớp tham số.
- **Khớp trên tập huấn luyện:** mọi phép biến đổi có tham số (danh sách mã MO, bộ điền khuyết, bộ phát hiện ngoại lai, bộ chuẩn hóa, bộ mã hóa, tập đặc trưng) được khớp trên tập huấn luyện (16000 dòng) rồi chỉ `transform` sang tập kiểm tra.
- **So sánh:** mọi phân tích so sánh chạy trên tập huấn luyện, bằng CV 5-fold; bước chọn đặc trưng được đặt bên trong từng fold.
- **Tập kiểm tra:** tập kiểm tra (4000 dòng) chỉ dùng một lần ở cuối. Vì vậy số liệu ở notebook 02 khác đôi chút so với thống kê trên toàn bộ 20000 dòng ở notebook 01.

## Chương 2 – Dữ liệu ảnh: Weather

**Dữ liệu.** [Weather Dataset](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) gồm 6862 ảnh, 11 lớp thời tiết (tỉ lệ mất cân bằng = 5), không có ảnh lỗi. Kích thước ảnh rất khác nhau, từ 117×91 đến 4863×3174 (trung vị 400×280). Về chế độ màu: 6688 ảnh RGB, 88 ảnh xám (`L`), 84 ảnh `RGBA` và 2 ảnh `P`.

**[03 – EDA](03_EDA_image.ipynb).** (1) Phân phối điểm ảnh theo kênh màu; (2) mất cân bằng lớp; (3) ảnh trùng lặp bằng pHash; (4) độ sáng và độ tương phản theo lớp. Notebook tự tải ảnh từ Kaggle nếu chưa có (xem README).

**[04 – Tiền xử lý](04_preprocessing_image.ipynb).** Các bước lần lượt là thay đổi kích thước, không gian màu, chuẩn hóa, tăng cường dữ liệu, PCA, phát hiện cạnh, kiểm tra độ ổn định và quy trình cuối.

- **Chia tập:** 482 ảnh trùng hoặc gần trùng (pHash) được loại trước khi chia, còn 6380 ảnh. Phần còn lại được chia *phân tầng* thành tập huấn luyện 4083 / tập xác thực 1021 / tập kiểm tra 1276 (64/16/20%), nên cùng một ảnh không thể nằm ở hai tập.
- **Đọc ảnh:** mỗi ảnh được đọc một lần, chuyển RGB và thay đổi kích thước về $128\times128$; các kích thước nhỏ hơn được sinh từ bản này.
- **Thí nghiệm ablation:**
  - Mọi kỹ thuật được đánh giá bằng cùng một bộ phân loại trên vector điểm ảnh: PCA 100 thành phần (khớp trên tập huấn luyện) rồi đến Logistic Regression (`class_weight='balanced'`) và k-NN ($k = 5$).
  - Mốc cơ sở là $32\times32$, RGB, Min-Max $[0,1]$, không tăng cường dữ liệu. Mỗi thí nghiệm chỉ đổi một yếu tố, so sánh trên tập xác thực. Mức ngẫu nhiên của F1-macro là $1/11 \approx 0.091$.
- **Ổn định:** mỗi lựa chọn được kiểm tra lại qua 5 lần chia tập huấn luyện/tập xác thực bằng kiểm định t cặp.
- **Tập kiểm tra:** mọi thống kê chuẩn hóa và PCA chỉ khớp trên tập huấn luyện. Tập kiểm tra chỉ dùng một lần ở cuối.

## Kết quả chính

| | CrimeCast (Random Forest) | Weather (PCA + LR / k-NN) |
|---|---|---|
| Phát hiện quan trọng từ EDA | Tọa độ (0, 0) tạo tương quan giả; `Part 1-2`, `Status` rò rỉ nhãn; thiếu dữ liệu không MCAR | 7.02% ảnh trùng; màu, độ sáng, độ tương phản khác biệt có ý nghĩa giữa các lớp |
| Quy trình | kNN(10), cờ ngoại lai, RobustScaler, Ordinal, top-50 ANOVA+χ², trọng số lớp | Loại trùng; 32 px, RGB, Min-Max (mặc định; không lựa chọn nào tốt hơn có ý nghĩa qua 5 lần chia) |
| F1-macro trên tập kiểm tra | từ 0.632 lên 0.691 | LR 0.495, k-NN 0.388 |
