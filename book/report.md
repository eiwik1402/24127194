# Báo cáo: phân tích, so sánh và thảo luận

Báo cáo tổng hợp kết quả của các notebook và thảo luận chúng. Mọi con số trong báo cáo được lấy từ output của notebook tương ứng (các biến Python được ghi trong ngoặc `...` để đối chiếu). Mức ý nghĩa dùng chung $\alpha = 0.05$.

| Chương | Nội dung | Notebook |
|---|---|---|
| 1 | EDA: 1.1 CrimeCast (bảng), 1.2 Weather (ảnh) | [01_EDA_tabular](01_EDA_tabular.ipynb), [03_EDA_image](03_EDA_image.ipynb) |
| 2 | Tiền xử lý CrimeCast | [02_preprocessing_tabular](02_preprocessing_tabular.ipynb) |
| 3 | Tiền xử lý dữ liệu ảnh thời tiết | [04_preprocessing_image](04_preprocessing_image.ipynb) |

---

## Chương 1. Phân tích khám phá dữ liệu (EDA)

### 1.1. Dữ liệu bảng – CrimeCast

Tập CrimeCast gồm **20000 bản ghi, 22 thuộc tính** (9 số, 13 phân loại/chuỗi) mô tả các vụ phạm tội. Nhãn là `Crime_Category` (6 lớp). Tập dữ liệu thỏa yêu cầu của đề: ≥ 10 thuộc tính, ≥ 10000 bản ghi, có cả thuộc tính số lẫn phân loại, và có nhiều cột thiếu trên 5%.

#### 1.1.1. Kiểm tra phân phối

Với $n = 20000 > 5000$, mọi thuộc tính số được kiểm định bằng D'Agostino-Pearson (kể cả `Weapon_Used_Code` với 7335 giá trị không thiếu).

| Thuộc tính | p-value | Skew | Kurtosis | Kết luận | Đề xuất |
|---|---|---|---|---|---|
| `Latitude` | ≈ 0 | −15.85 | 250.0 | Không chuẩn | PowerTransformer / Robust |
| `Longitude` | ≈ 0 | 15.92 | 251.4 | Không chuẩn | PowerTransformer / Robust |
| `Time_Occurred` | ≈ 0 | −0.47 | −0.72 | Không chuẩn | Robust / MinMax |
| `Victim_Age` | 1.8e-307 | 0.11 | −0.75 | Không chuẩn | Robust / MinMax |
| `Area_ID`, `Reporting_District_no`, `Part 1-2`, `Premise_Code`, `Weapon_Used_Code` | ≈ 0 | – | – | Không chuẩn | là mã phân loại → encoding |

![Histogram các thuộc tính số](figures/tabular/eda_hist.png)

![Q-Q plot](figures/tabular/eda_qq.png)

**Thảo luận.**

- **Không thuộc tính nào chuẩn.** Với $n = 20000$, kiểm định chuẩn có lực rất cao, nên chỉ cần lệch nhỏ cũng bị bác bỏ. Kết luận này không chỉ dựa vào p-value: histogram và Q-Q plot cũng cho thấy lệch rõ rệt.
- **Tọa độ.** Độ nhọn của `Latitude`/`Longitude` (≈ 250) không phải do bản chất dữ liệu: có **78 dòng tọa độ (0, 0)**, nằm cách xa Los Angeles hàng nghìn km. Đây là lỗi nhập liệu, cần xử lý trước khi chuẩn hóa.
- **Tuổi nạn nhân.** `Victim_Age` có **4834 dòng ≤ 0**. Đây là các vụ có nạn nhân là tổ chức hoặc phương tiện (xem 1.1.3), nên phân phối tuổi thực có hai thành phần trộn lẫn.
- **Cột mã.** 5 cột "số" thực chất là mã phân loại. Kiểm định chuẩn trên chúng không có ý nghĩa, nên chúng được mã hóa thay vì chuẩn hóa.
- **Hệ quả cho tiền xử lý.** Không dùng z-score như giả định mặc định. Ưu tiên các phép biến đổi bền với lệch/ngoại lai (Robust, Quantile), được kiểm chứng ở mục 2.4.

#### 1.1.2. Tương quan đa biến

![Heatmap Pearson và Spearman](figures/tabular/eda_corr_heatmap.png)

| Cặp | Pearson | Spearman | Ghi chú |
|---|---|---|---|
| `Area_ID` – `Reporting_District_no` | 0.999 | 0.999 | VIF ≈ 517 cho cả hai |
| `Latitude` – `Longitude` | −0.999 | −0.545 | còn −0.572 sau khi bỏ tọa độ 0 |
| `Part 1-2` – `Weapon_Used_Code` | 0.420 | 0.357 | |

**Thảo luận.**

- **`Area_ID` ↔ `Reporting_District_no`.** Đây là đa cộng tuyến thật: mã quận báo cáo được đánh số theo khu vực (vd. 1563 thuộc Area 15). Cả Pearson và Spearman đều ≈ 1, VIF ≈ 517. **Xử lý:** giữ `Area_ID` (21 mức), bỏ `Reporting_District_no` (1120 mức).
- **`Latitude` ↔ `Longitude`.** Đây là một **ví dụ về tương quan giả do ngoại lai**. Pearson = −0.999 chỉ vì 78 điểm (0, 0) nằm cách xa đám mây chính, kéo đường hồi quy theo. Spearman (dựa trên hạng) chỉ −0.545, và Pearson giảm về −0.572 khi bỏ các điểm này. So sánh Pearson với Spearman đã giúp phát hiện vấn đề. Sau khi sửa, VIF của tọa độ chỉ ≈ 1.5–1.7.
- **Cặp mã – mô tả.** Bốn cặp (`Area_ID`/`Area_Name`, `Premise_Code`/`Premise_Description`, `Weapon_Used_Code`/`Weapon_Description`, `Status`/`Status_Description`) có quan hệ 1–1: mỗi mã ứng với đúng một mô tả. Đây là **đa cộng tuyến hoàn hảo** mà ma trận tương quan số không thấy được. **Xử lý:** bỏ cột mô tả.
- Các thuộc tính còn lại có VIF ≤ 1.1, nên không cần PCA hay regularization riêng cho đa cộng tuyến.

#### 1.1.3. Phân tích giá trị thiếu

| Cột | % thiếu |
|---|---|
| `Cross_Street` | 82.76 |
| `Weapon_Used_Code`, `Weapon_Description` | 63.32 |
| `Modus_Operandi` | 13.70 |
| `Victim_Sex`, `Victim_Descent` | 13.12 |
| `Premise_Description` | 0.02 (5 dòng) |

![Missing data matrix](figures/tabular/eda_missing_matrix.png)

![Missing data matrix sắp theo Crime_Category](figures/tabular/eda_missing_matrix_sorted.png)

![Heatmap tương quan thiếu](figures/tabular/eda_missing_heatmap.png)

**Little's MCAR test** (thuật toán EM tự cài đặt, 14 mẫu thiếu): $\chi^2 = 13747.9$, df = 136, **p ≈ 0** → bác bỏ giả thuyết dữ liệu thiếu hoàn toàn ngẫu nhiên (`little_result`). Kiểm định χ²/Mann-Whitney giữa chỉ báo thiếu và các biến quan sát được cũng cho p rất nhỏ ở mọi cột, trừ `Premise_Description` (`missing_assoc_pvalues`).

| Cột | Cơ chế | Lý giải |
|---|---|---|
| `Cross_Street` | MAR / thiếu do cấu trúc | Chỉ ghi khi vụ việc xảy ra ở giao lộ. Thiếu phụ thuộc kiểu vị trí và khác nhau giữa các lớp (76–97%) |
| `Weapon_Used_Code`/`Description` | MNAR (thiếu mang ý nghĩa) | Thiếu vì *không có vũ khí*: giá trị thiếu phụ thuộc chính giá trị đó. Hai cột luôn thiếu cùng lúc |
| `Victim_Sex`/`Victim_Descent` | MAR | Hai cột thiếu đồng thời 100%. **100% dòng thiếu có `Victim_Age = 0`**, tập trung ở Property Crimes, tại STREET/PARKING LOT (nạn nhân là xe hoặc tổ chức) |
| `Modus_Operandi` | MAR | Tỉ lệ thiếu 0.2% ở Violent Crimes nhưng 22.5% ở Property Crimes |
| `Premise_Description` | MCAR | 5 dòng, không liên hệ với biến nào (p > 0.3); `Premise_Code` vẫn có |

**Thảo luận.**

- **Missingno cho thấy rõ cấu trúc.** Ma trận thiếu sau khi sắp theo `Crime_Category` cho thấy các khối thiếu tập trung theo lớp. Heatmap thiếu cho tương quan = 1 giữa các cặp cột thiếu cùng lúc.
- **Little's test bác bỏ MCAR rất mạnh.** Điều này loại trừ việc xóa dòng (listwise deletion): nếu xóa, mẫu còn lại sẽ lệch về các lớp ít thiếu, vd. bỏ gần hết Property Crimes khi xóa theo `Weapon_Used_Code`.
- **Hạn chế của kiểm định.** Little's test giả định phân phối chuẩn nhiều chiều. Các cột phân loại được đưa vào dưới dạng tần suất, và dữ liệu không chuẩn (1.1.1), nên p-value chỉ mang tính chỉ dẫn. Kết luận vẫn vững vì các kiểm định từng cặp (phi tham số) cho cùng kết quả.
- **Hệ quả cho tiền xử lý.** Phần lớn giá trị thiếu ở đây *mang thông tin*, không phải lỗi. Vì vậy chúng được mã hóa thành nhãn/cờ riêng (`has_weapon`, `'U'`, `has_cross_street`) thay vì điền bằng mode. Điền khuyết thống kê chỉ áp dụng cho giá trị số bị lỗi (tọa độ 0, tuổi ≤ 0) ở mục 2.2.

### 1.2. Dữ liệu ảnh – Weather Dataset

Tập Weather (Kaggle) gồm **6862 ảnh, 11 lớp** thời tiết, không có ảnh lỗi. Kích thước ảnh rất khác nhau: từ 117×91 đến 4863×3174 (trung vị 400×280). Về chế độ màu: 6688 ảnh RGB, 88 ảnh xám (`L`), 84 ảnh `RGBA` và 2 ảnh `P`.

#### 1.2.1. Phân phối giá trị pixel

![Histogram và KDE pixel toàn tập](figures/image/pixel_hist_kde.png)

![KDE theo lớp](figures/image/pixel_kde_by_class.png)

| Kênh | Mean (0–1) | Std (0–1) | % pixel = 0 | % pixel = 255 |
|---|---|---|---|---|
| R | 0.514 | 0.258 | 0.69 | 0.75 |
| G | 0.524 | 0.245 | 0.46 | 0.65 |
| B | 0.499 | 0.281 | 1.18 | 0.97 |

**Thảo luận.**

- **Toàn tập.** Ba kênh trải rộng khắp 0–255 với trung bình gần 0.5, tỉ lệ pixel bão hòa thấp (≤ 1.2%). Ảnh nhìn chung được phơi sáng hợp lý.
- **Kênh B** có độ phân tán lớn nhất và nhiều pixel 0 nhất. Lý do là các ảnh bầu trời (xanh) và ảnh đêm (`lightning`) cùng tồn tại.
- **Theo lớp, phân phối khác biệt rõ.** `lightning` dồn về vùng tối, còn `snow`, `rime`, `fogsmog` dồn về vùng sáng. Như vậy phân phối màu tự nó đã là đặc trưng phân biệt lớp.
- **Hệ quả.** Chuẩn hóa theo từng kênh bằng `CHANNEL_MEAN`/`CHANNEL_STD` (tính lại trên tập train). Không chuẩn hóa từng ảnh về cùng phân phối, vì như vậy sẽ xóa mất tín hiệu độ sáng.

#### 1.2.2. Mất cân bằng lớp

![Số ảnh mỗi lớp](figures/image/class_counts.png)

Lớp đông nhất là `rime` (1160 ảnh, 16.9%); lớp ít nhất là `rainbow` (232 ảnh, 3.4%). **Imbalance ratio = 5.0** (`imbalance_ratio`). Ba lớp vượt ngưỡng 3× lớp ít nhất: `rime` (5.0×), `fogsmog` (3.67×), `dew` (3.01×) (`over_3x`).

**Thảo luận.**

- **Mức độ mất cân bằng.** Đây là mất cân bằng *vừa phải* (IR = 5), nhẹ hơn nhiều so với CrimeCast (IR ≈ 65). Accuracy vẫn có thể bị lớp `rime` chi phối, nên cần đánh giá bằng F1-macro.
- **`sandstorm` sát ngưỡng.** Lớp này ở mức 2.98×, nên ngưỡng 3× là một quy ước. Ba lớp hiếm nhất (`rainbow`, `lightning`, `frost`) đáng quan tâm hơn.
- **Đề xuất.** Chia tập stratified, dùng class weight hoặc augmentation có trọng tâm cho lớp ít ảnh. Cần lưu ý rằng sau khi loại trùng (1.2.3), số ảnh mỗi lớp thay đổi, nên tỉ lệ cần được tính lại.

#### 1.2.3. Ảnh trùng lặp (pHash)

pHash 64 bit được cài đặt thủ công (DCT-II trên ảnh 32×32, lấy khối 8×8 tần số thấp). Kiểm chứng: ảnh thu nhỏ 50% và ảnh nén JPEG chất lượng 40 chỉ lệch **2/64 bit** so với ảnh gốc, trong khi hai ảnh khác nhau lệch **32/64 bit** (`phash_check`).

![Ví dụ cặp trùng và gần trùng](figures/image/duplicate_examples.png)

| Hạng mục | Giá trị |
|---|---|
| Cặp trùng (Hamming = 0) | 381 (2 cặp khác lớp) |
| Cặp gần trùng (1 ≤ d ≤ 5) | 165 (4 cặp khác lớp) |
| Nhóm trùng / số ảnh trong nhóm | 413 / 890 |
| Ảnh cần loại | **482 / 6862 = 7.02%** (`duplicate_rate`) |
| Nhóm có nhãn mâu thuẫn | 5 (2 nhóm `rime`/`glaze`, 3 nhóm `fogsmog`/`sandstorm`) |
| Lớp bị trùng nhiều nhất | `glaze` (129 ảnh bị loại) |

**Thảo luận.**

- **Nguồn gốc ảnh trùng.** Tỉ lệ trùng 7% là đáng kể. Phần lớn là cùng một ảnh tải về nhiều lần với kích thước hoặc độ nén khác nhau, nên mã băm mật mã (MD5) sẽ không phát hiện được. pHash bắt được nhờ chỉ dựa trên cấu trúc tần số thấp.
- **Rủi ro rò rỉ dữ liệu.** Nếu không loại trùng, cùng một ảnh có thể rơi vào cả train và test, làm hiệu năng bị thổi phồng. Vì vậy việc loại trùng phải làm **trước** khi chia tập.
- **Nhiễu nhãn.** Các nhóm có nhãn mâu thuẫn là nhiễu nhãn thật: cùng một ảnh được gán hai lớp. Các cặp lớp này (`rime`/`glaze`, `fogsmog`/`sandstorm`) cũng là những cặp dễ nhầm về mặt thị giác. Vì không xác định được nhãn đúng, toàn bộ nhóm bị loại.
- **Ngưỡng d ≤ 5** là một lựa chọn cân bằng. Ngưỡng lớn hơn có thể gộp nhầm các ảnh khác nhau nhưng có bố cục giống nhau, vd. hai ảnh bầu trời đồng màu.

#### 1.2.4. Độ sáng và độ tương phản theo lớp

![Boxplot độ sáng và độ tương phản theo lớp](figures/image/brightness_contrast_box.png)

![Độ sáng và độ tương phản](figures/image/brightness_vs_contrast.png)

Kiểm định Kruskal-Wallis (`kruskal_results`): độ sáng có $H = 2131.0$, p ≈ 0; độ tương phản có $H = 1342.5$, p ≈ 2.5e-282. Ngoài ra có 23 ảnh rất tối (mean < 30), 11 ảnh rất sáng (mean > 225) và 65 ảnh tương phản rất thấp (std < 15).

**Thảo luận.**

- **Khác biệt giữa các lớp có ý nghĩa thống kê** ở cả hai đại lượng. Kruskal-Wallis được chọn vì không giả định phân phối chuẩn.
- **Độ sáng.** `lightning` tối nhất (trung bình ≈ 80, ảnh chụp ban đêm), tiếp theo là `dew` (≈ 107, ảnh cận cảnh). `snow` và `rime` sáng nhất (nền tuyết/băng trắng, trung bình ≈ 155).
- **Độ tương phản.** `rainbow`, `sandstorm`, `fogsmog` thấp nhất (σ ≈ 37–42), vì sương mù và bụi làm mờ chi tiết. `hail`, `glaze`, `rain`, `snow` cao nhất (σ ≈ 55–57).
- **Hệ quả.** Độ sáng và độ tương phản là *đặc trưng phân biệt lớp*. Augmentation brightness/contrast quá mạnh, hoặc cân bằng histogram trên mọi ảnh, có thể làm `fogsmog` trông giống `rain`. Chỉ nên dùng CLAHE có chọn lọc cho nhóm ảnh tương phản cực thấp, và giới hạn biên độ augmentation.

#### 1.2.5. Tổng kết EDA ảnh

| Hạng mục | Kết quả | Đề xuất tiền xử lý |
|---|---|---|
| Định dạng | 11 lớp, kích thước và chế độ màu không đồng nhất | Chuyển về RGB, resize về kích thước cố định |
| Phân phối pixel | Mean ≈ 0.51/0.52/0.50, std ≈ 0.26/0.25/0.28 | Z-score theo kênh (thống kê của train) |
| Mất cân bằng | IR = 5.0 | Stratified split, class weight / augmentation lớp ít |
| Trùng lặp | 7.02% dư thừa, 5 nhóm nhãn mâu thuẫn | Loại theo `duplicates_to_remove.csv` trước khi chia tập |
| Sáng/tương phản | Khác biệt có ý nghĩa giữa lớp | Giới hạn augmentation brightness/contrast |

---

## Chương 2. Tiền xử lý dữ liệu bảng – CrimeCast

### 2.1. Làm sạch và trích đặc trưng

Các quyết định ở bước làm sạch được rút trực tiếp từ Chương 1:

- Tọa độ 0 → NaN (lỗi nhập liệu, 1.1.2); tuổi ≤ 0 → NaN + cờ `victim_is_entity` (1.1.3).
- Bỏ các cột mô tả trùng với cột mã, bỏ `Reporting_District_no` (VIF ≈ 517) và `Location`.
- Thiếu mang ý nghĩa → nhãn/cờ riêng: `has_weapon`, `'U'`, `has_cross_street`.
- Trích đặc trưng mới: `report_delay_days`, `month`, `weekday`, `hour`, `mo_n_codes`, và multi-hot cho 20 mã MO phổ biến nhất.

Kết quả là ma trận **20000 × 40**. Chỉ còn giá trị thiếu ở `Latitude`/`Longitude` (78 dòng) và `Victim_Age` (4834 dòng).

### 2.2. Xử lý giá trị thiếu

Thí nghiệm: 8000 dòng đầy đủ, xóa 10% ô theo cơ chế MCAR (tỉ lệ thực tế 10.2%), lặp 3 seed.

| Chiến lược | RMSE Lat | RMSE Lon | RMSE Time | RMSE Age | RMSE Delay | **NRMSE TB** | Std giữa seed | Thời gian (s) |
|---|---|---|---|---|---|---|---|---|
| **kNN (k=10)** | **0.081** | **0.064** | 664.6 | 16.01 | 130.6 | **0.878** | 0.021 | 2.1 |
| kNN (k=5) | 0.082 | 0.064 | 688.2 | 16.76 | 136.4 | 0.904 | 0.017 | 2.2 |
| MICE | 0.093 | 0.079 | **639.1** | **15.32** | **128.5** | 0.909 | 0.023 | 0.36 |
| kNN (k=3) | 0.086 | 0.065 | 723.4 | 17.72 | 147.4 | 0.954 | 0.009 | 2.5 |
| Mean | 0.113 | 0.103 | 641.4 | 15.56 | 131.4 | 0.997 | 0.014 | 0.005 |
| Median | 0.114 | 0.106 | 645.1 | 15.77 | 134.0 | 1.013 | 0.014 | 0.010 |
| Mode | 0.143 | 0.130 | 657.4 | 19.09 | 134.0 | 1.157 | 0.028 | 0.018 |

![NRMSE theo thuộc tính](figures/tabular/imputation_nrmse.png)

![Phân phối giá trị điền Victim_Age](figures/tabular/imputation_kde_victim_age.png)

KS test giữa giá trị thật và giá trị điền của `Victim_Age` (`ks_imputed`): Median p = 4.9e-91, kNN(10) p = 2.7e-33, MICE p = 3.3e-80.

**Thảo luận.**

- **Mean, Median, Mode chỉ là mức nền.** NRMSE của chúng ≈ 1.00 / 1.01 / 1.16. Theo định nghĩa, NRMSE = 1 tương đương dự đoán mọi giá trị bằng trung bình: chúng không khai thác thông tin từ các cột khác. Mode tệ nhất, vì với biến liên tục (hàng nghìn giá trị tọa độ), mode chỉ là một điểm tùy ý.
- **k-NN thắng nhờ cấu trúc không gian.** RMSE của `Latitude` giảm 28% (0.113 → 0.081), của `Longitude` giảm 38% (0.103 → 0.064), vì các vụ cùng `Area_ID` nằm gần nhau.
- **Ảnh hưởng của $k$.** $k$ tăng thì NRMSE giảm (0.954 → 0.904 → 0.878). Dữ liệu nhiều nhiễu, nên trung bình trên nhiều láng giềng giảm phương sai mạnh hơn mức tăng độ chệch. Ngược lại, $k = 3$ ổn định nhất giữa các seed (std 0.009) nhưng sai số cao.
- **MICE tốt nhất ở 3/5 cột** (`Time_Occurred`, `Victim_Age`, `report_delay_days`). MICE là hồi quy tuyến tính, nên khai thác được quan hệ tuyến tính yếu với các cờ `has_weapon`, `Part 1-2`. Nhưng nó thua k-NN rõ ở tọa độ, vì quan hệ giữa `Area_ID` (mã danh nghĩa) và vị trí là phi tuyến. Lợi thế của MICE ở 3 cột kia rất nhỏ (chỉ 1–2% so với Mean), nên tổng NRMSE vẫn thua k-NN.
- **`Time_Occurred` và `report_delay_days` gần như không dự đoán được** (NRMSE ≈ 1 với mọi phương pháp). Đây là giới hạn của dữ liệu, không phải của thuật toán.
- **Giữ hình dạng phân phối.** Mọi phương pháp đều bị KS bác bỏ: giá trị điền luôn "co" về trung tâm hơn giá trị thật. Tuy vậy, k-NN có p lớn hơn Median $10^{58}$ lần, tức méo phân phối ít nhất. Median tạo một gai nhọn tại trung vị.

**Lựa chọn: kNN (k = 10)** (`BEST_IMPUTER`), vì sai số trung bình nhỏ nhất, ổn định giữa các seed và giữ phân phối tốt nhất. Chi phí thời gian (2 s cho 8000 dòng) chấp nhận được. **Hạn chế:** thí nghiệm giả định MCAR, nhưng `Victim_Age` thực tế thiếu theo MAR (nạn nhân là tổ chức, 1.1.3). Giá trị điền cho các dòng đó là "tuổi giả định", vì vậy cờ `victim_is_entity` được giữ lại để mô hình phân biệt.

### 2.3. Phát hiện và xử lý ngoại lai

| Phương pháp | Tỉ lệ ngoại lai | Số thuộc tính bị KS bác bỏ sau khi loại (/6) |
|---|---|---|
| IQR | 21.98% | 6 |
| Z-score (> 3) | 3.34% | 1 |
| IForest c = 0.01 / 0.05 / 0.1 | 1.0% / 5.0% / 10.0% | 0 / 1 / 6 |
| LOF k = 10 / 20 / 50 | 0.57% / 0.50% / 0.38% | 0 / 0 / 0 |
| DBSCAN (eps = 1.19, min_samples = 12, 3 cụm) | 7.10% | 2 |

Tỉ lệ ngoại lai IQR theo thuộc tính: `report_delay_days` 15.4%, `mo_n_codes` 3.0%, `Victim_Age` 2.4%, `Latitude` 2.3%, `Longitude` và `Time_Occurred` 0%.

![Chọn eps cho DBSCAN](figures/tabular/outlier_dbscan_kdistance.png)

![Tỉ lệ phát hiện và Jaccard](figures/tabular/outlier_rates_jaccard.png)

![Ngoại lai trên mặt phẳng tọa độ và tuổi – độ trễ](figures/tabular/outlier_scatter.png)

KS p-value khi loại ngoại lai, ở thuộc tính bị ảnh hưởng nhiều nhất `report_delay_days`: IQR 4e-182, DBSCAN 1e-36, IForest 0.1 3e-11, IForest 0.05 2e-7, Z-score 3.5e-3, IForest 0.01 0.31, LOF ≈ 1.

Tỉ lệ ngoại lai theo lớp (χ² ngoại lai ⟂ lớp: p ≈ 0 với IQR và DBSCAN, 1.6e-292 với IForest, 2.4e-40 với LOF):

| Lớp | IQR | IForest 0.05 | LOF 20 | DBSCAN |
|---|---|---|---|---|
| Crimes against Persons | 0.444 | 0.249 | 0.067 | 0.227 |
| Crimes against Public Order | 0.154 | 0.035 | 0.004 | 0.046 |
| Fraud and White-Collar Crimes | **0.669** | 0.239 | 0.013 | **0.429** |
| Other Crimes | 0.140 | 0.011 | 0.000 | 0.039 |
| Property Crimes | 0.202 | 0.026 | 0.003 | 0.045 |
| Violent Crimes | 0.154 | 0.052 | 0.005 | 0.037 |

**Thảo luận.**

- **Quy tắc đơn biến không phù hợp với dữ liệu này.** IQR gắn cờ 22% số dòng, gần hết là do đuôi phải dài *tự nhiên* của `report_delay_days`: phần lớn vụ được báo trong 0–1 ngày, một số trễ hàng tháng. IQR giả định phân phối gần đối xứng, nên gọi cả đuôi tự nhiên là ngoại lai. Z-score chỉ gắn cờ 3.3% vì bị *masking*: chính các giá trị cực trị làm $\sigma$ phình to, nâng ngưỡng 3σ lên. Cả hai đều dựa trên giả định chuẩn, trong khi 1.1.1 đã cho thấy không cột nào chuẩn.
- **Với Isolation Forest, tỉ lệ là siêu tham số chứ không phải kết quả.** Tỉ lệ bằng đúng `contamination`, và các tập lồng nhau (Jaccard 0.01/0.05 ≈ 0.2 = tỉ số kích thước). Câu hỏi thực sự là chọn ngưỡng nào, và KS cho câu trả lời: c = 0.01 không làm thay đổi phân phối, c = 0.1 làm thay đổi cả 6 thuộc tính.
- **LOF bắt một loại ngoại lai khác.** LOF so mật độ *cục bộ*, nên gắn cờ rất ít (< 0.6%). Đó là các điểm lạc giữa các cụm, chẳng hạn tọa độ nằm giữa hai khu vực, không phải giá trị cực trị toàn cục. Jaccard giữa LOF và IQR/IForest thấp. Khi `n_neighbors` tăng, tỉ lệ giảm, vì mật độ tham chiếu trơn hơn.
- **DBSCAN nằm giữa hai nhóm trên.** Với eps chọn theo khuỷu k-distance, DBSCAN cho 7.1% nhiễu và chồng nhiều với IForest/IQR, vì cũng bắt đuôi độ trễ báo cáo. Kết quả phụ thuộc mạnh vào eps: eps nhỏ hơn một chút sẽ tăng tỉ lệ nhiễu đáng kể.
- **Phương pháp càng gắn cờ nhiều thì phân phối càng bị bóp méo.** Thứ hạng KS khớp với tỉ lệ phát hiện. Với n = 20000, KS rất nhạy, nhưng giá trị $D$ (`ks_outlier_D`) của IQR ở `report_delay_days` vẫn lớn, cho thấy thay đổi có ý nghĩa thực tế.
- **Ngoại lai mang thông tin về nhãn.** 67% vụ Fraud bị IQR gắn cờ: lừa đảo thường được phát hiện và báo cáo muộn. Nếu xóa ngoại lai, ta sẽ xóa có hệ thống lớp Fraud và lớp hiếm Crimes against Persons.

**Quyết định:** *không xóa dòng*. Thay vào đó: (1) thêm cờ `is_outlier` = IForest(0.05) ∪ LOF(20) (5.29% dòng), kết hợp ngoại lai toàn cục và cục bộ; (2) dùng `log1p(report_delay_days)` để nén đuôi; (3) dùng scaler bền với ngoại lai (mục 2.4).

### 2.4. Chuẩn hóa dữ liệu

| Scaler | Levene W (giữa thuộc tính) | Var max/min | p Levene giữa lớp: `Latitude` | `Longitude` | `Time_Occurred` | `Victim_Age` |
|---|---|---|---|---|---|---|
| Raw | 40500 | 3.9e7 | 5.7e-05 | 3.0e-08 | 5.2e-42 | 2.6e-75 |
| MinMax | 1804 | 3.61 | 5.7e-05 | 3.0e-08 | 5.2e-42 | 2.6e-75 |
| Z-score | **214** | **1.00** | 5.7e-05 | 3.0e-08 | 5.2e-42 | 2.6e-75 |
| Robust | 402 | 3.69 | 5.7e-05 | 3.0e-08 | 5.2e-42 | 2.6e-75 |
| Quantile-uniform | 1090 | – | 7.9e-07 | 2.1e-06 | 2.2e-67 | 5.3e-141 |
| Quantile-normal | 6265 | – | 9.5e-07 | **0.046** | 1.5e-04 | 1.6e-103 |

Skewness sau biến đổi: Raw/MinMax/Z/Robust giữ nguyên (`log_report_delay` 2.29, `Longitude` −0.73). Quantile-uniform đưa mọi cột về khoảng [−0.1, 0.22]. Quantile-normal đưa về ≈ 0, trừ `Time_Occurred` (−1.25) và `mo_n_codes` (−1.12).

![Violin plot sau các phép chuẩn hóa](figures/tabular/scaling_violin.png)

**Thảo luận.**

- **Levene giữa các thuộc tính.** Dữ liệu thô có phương sai chênh nhau $3.9\times10^7$ lần, chủ yếu giữa tọa độ (đơn vị độ) và `Time_Occurred` (dạng HHMM). Z-score đưa mọi phương sai về đúng 1 nên có W nhỏ nhất. Min-Max và Robust chỉ cân bằng *khoảng*/IQR, phương sai vẫn chênh 3.6–3.7 lần. Levene vẫn bác bỏ ở mọi phương pháp vì nó đo *độ lệch tuyệt đối quanh trung vị*, và đại lượng này phụ thuộc cả hình dạng phân phối, không chỉ thang đo.
- **Một kết quả đáng chú ý của Quantile-normal.** W lớn (6265) dù phương sai các cột gần bằng nhau. Nguyên nhân là các cột rời rạc (`mo_n_codes` có vài giá trị, `Time_Occurred` tập trung ở giờ tròn) bị ép thành dạng bậc thang, nên độ lệch tuyệt đối khác hẳn cột liên tục.
- **Levene giữa các lớp — nhận xét quan trọng nhất.** Min-Max, Z-score và Robust là phép biến đổi *affine* $x' = ax + b$. Mọi tỉ số phương sai đều bất biến dưới phép biến đổi này, nên p-value giống hệt dữ liệu thô đến từng chữ số. **Scaling tuyến tính không thể sửa dị phương sai giữa các nhóm.** Chỉ phép biến đổi phi tuyến (Quantile) mới thay đổi được: Quantile-normal đưa `Longitude` về sát ngưỡng (p = 0.046) và `Time_Occurred` từ 1e-42 lên 1e-4. Nhưng nó cũng làm `Victim_Age` tệ hơn (1e-75 → 1e-103). Dị phương sai giữa các loại tội phạm là bản chất dữ liệu.
- **Violin plot.** Ba scaler tuyến tính chỉ đổi trục, giữ nguyên hình dạng: lệch, đa đỉnh của tọa độ, đuôi của độ trễ. Quantile cho hình dạng đồng nhất nhưng phá khoảng cách tương đối giữa các giá trị, và tạo "bậc" ở cột rời rạc.

**Lựa chọn:**

- **RobustScaler** cho pipeline chung. Lý do: dữ liệu không chuẩn (1.1.1) và ngoại lai được giữ lại (2.3). Robust dùng median/IQR nên không bị ngoại lai kéo lệch như Min-Max hay Z-score.
- **Quantile-normal** khi dùng mô hình giả định chuẩn (LDA, mô hình tuyến tính Gauss).
- Với mô hình cây (RF/GB), mọi phép biến đổi đơn điệu đều không ảnh hưởng đến kết quả.

### 2.5. Mã hóa biến phân loại

Cột ít mức (≤ 24): `Area_ID`, `Status`, `Victim_Sex`, `Victim_Descent`, `month`, `weekday`, `hour`. Cột nhiều mức (> 20): `Premise_Code` (217 mức), `Weapon_Used_Code` (58 mức).

| Encoder | Số đặc trưng | Cột mã hóa | VIF max (cột mã hóa) | VIF median | # VIF > 10 | PC1 var | # PC cho 95% | **CV F1-macro** |
|---|---|---|---|---|---|---|---|---|
| One-Hot | 258 | 227 | 1174 | 1.05 | 31 | 0.022 | 221 | 0.679 ± 0.033 |
| Ordinal | 40 | 9 | 1392 | 1.46 | 3 | 0.127 | 32 | **0.693 ± 0.037** |
| Target (CV) | 85 | 54 | **6.1e9** | 3.7e5 | 53 | 0.153 | 51 | 0.626 ± 0.031 |
| Binary | 125 | 94 | 1154 | 2.62 | 31 | 0.051 | 99 | 0.685 ± 0.030 |
| Frequency | 40 | 9 | **36.9** | 1.36 | **2** | 0.126 | 33 | 0.690 ± 0.034 |

Kiểm chứng leakage (`leak_check`): target encoding tính trên toàn tập (naive) cho F1 = **0.466**, bản cross-fitted cho F1 = **0.447**.

**Thảo luận.**

- **Đa cộng tuyến mới phát sinh** do mã hóa có ba nguồn:
  1. *Target encoding*: mỗi biến sinh 6 cột xác suất lớp có tổng theo hàng bằng 1 — đa cộng tuyến hoàn hảo theo cấu trúc, nên VIF lên tới $6\times10^9$. Ngoài ra, target encoding của các biến khác nhau cùng mã hóa thông tin về nhãn nên tương quan chéo với nhau (median VIF $3.7\times10^5$).
  2. *One-Hot/Binary*: `Victim_Sex_U` và `Victim_Descent_U` là hai cột giống hệt nhau (VIF ≈ 1170), vì hai biến luôn thiếu cùng lúc (1.1.3). Một quan sát từ EDA đã quay lại thành vấn đề sau khi mã hóa.
  3. *`hour` ↔ `Time_Occurred`*: giờ là hàm của thời điểm. Ordinal (VIF 1392) và One-Hot (`hour_21` ≈ 800) đều bị ảnh hưởng. Frequency làm "mờ" quan hệ này (tần suất của giờ không còn tuyến tính theo thời điểm), nên có VIF thấp nhất.
- **Hiệu năng.** Ordinal, Frequency, Binary và One-Hot chênh nhau tối đa 0.014 F1, nhỏ hơn một độ lệch chuẩn CV (≈ 0.03), tức **không khác biệt có ý nghĩa**. Mô hình cây không bị ảnh hưởng bởi thứ tự giả của Ordinal, vì nó tách được nhiều lần trên cùng một biến. Chỉ Target encoding kém rõ rệt (−0.067).
- **Vì sao Target encoding kém.** Cross-fitting thêm nhiễu vào giá trị mã hóa: cùng một mức có giá trị khác nhau ở các fold. Làm trơn (smoothing) kéo các mức hiếm về trung bình chung, làm mất tín hiệu của các `Premise_Code` hiếm nhưng đặc trưng. Đây là cái giá phải trả để tránh leakage.
- **Leakage có thật và đo được.** Bản naive cao hơn ~0.02 F1. Phần chênh này là "độ lạc quan giả": với một mức hiếm chỉ xuất hiện vài lần, giá trị mã hóa gần như *chính là nhãn* của các dòng đó. Trong triển khai thật, phần chênh này sẽ biến mất. Vì vậy encoder bắt buộc phải nằm trong `Pipeline`.
- **Số chiều và thông tin.** One-Hot cần 221 thành phần cho 95% phương sai (PC1 chỉ 2.2%): thông tin phân tán trên nhiều cột thưa. Ordinal và Frequency nén lại còn 40 cột với F1 tương đương.

**Lựa chọn:**

- **Ordinal** (F1 cao nhất, `BEST_ENCODER`) hoặc **Frequency** (F1 tương đương, VIF thấp nhất) cho mô hình cây.
- Với mô hình tuyến tính, nên dùng **Frequency** hoặc One-Hot sau khi bỏ cột trùng (`Victim_Descent_U`, `hour` hoặc `Time_Occurred`).
- Tránh Target encoding trên tập này.

### 2.6. Lựa chọn và giảm chiều đặc trưng

Các phép lọc chạy trên biểu diễn One-Hot + số (258 đặc trưng: 6 số, 252 nhị phân/one-hot).

**Lọc thống kê.**

- ANOVA F: `log_report_delay` 1085, `mo_n_codes` 825, `Victim_Age` 199, `Longitude` 34, `Time_Occurred` 17, `Latitude` 14. Tất cả đều p ≈ 0.
- χ² top: `has_weapon` 7653, `Weapon_Used_Code_400` 7550, `mo_0416` 5869, `mo_0913` 4156, `Weapon_Used_Code_511` 3900. Có 168/252 đặc trưng p < 0.05 (`n_chi2_significant`).
- MI top: `has_weapon` 0.352, `Weapon_Used_Code_400` 0.217, `Part 1-2` 0.212, `mo_0344` 0.162, `mo_0416` 0.151.

![Top-15 đặc trưng theo MI, RF, GB](figures/tabular/fs_importance_top15.png)

**CV F1-macro (5-fold, Random Forest) theo số đặc trưng $k$:**

| k | ANOVA+χ² | Mutual Info | RF importance | GB importance |
|---|---|---|---|---|
| 5 | 0.238 | 0.422 | **0.529** | 0.499 |
| 10 | 0.394 | 0.607 | 0.585 | **0.655** |
| 15 | 0.462 | 0.612 | 0.673 | **0.686** |
| 20 | 0.553 | 0.694 | 0.684 | **0.698** |
| 30 | **0.724** | 0.693 | 0.698 | 0.686 |
| 50 | **0.730** | 0.692 | 0.689 | 0.698 |
| 258 (tất cả) | 0.688 | 0.666 | 0.679 | 0.686 |

- RFECV: chọn **33** đặc trưng, F1 = 0.691.
- PCA + RF: k = 2: 0.356, 5: 0.454, 10: 0.536, 20: 0.521, 30: 0.522, 50: 0.504.

![F1 theo số lượng đặc trưng và đường cong RFECV](figures/tabular/fs_f1_vs_k.png)

PCA cần 177 / 206 / 221 / 239 thành phần cho 80 / 90 / 95 / 99% phương sai. Silhouette theo nhãn: PCA-2D −0.194, t-SNE-2D −0.130.

![PCA và t-SNE](figures/tabular/fs_pca_tsne.png)

**Thảo luận.**

- **Ý nghĩa thống kê ≠ hữu ích.** Ở n = 20000, mọi thuộc tính số đều có p(ANOVA) ≈ 0, và 2/3 thuộc tính phân loại có p(χ²) < 0.05. P-value gần như không còn phân biệt được đặc trưng mạnh và yếu.
- **Hạn chế của ranking ANOVA+χ².** Ranking gộp theo p-value đặt 6 biến số lên đầu (p làm tròn về 0) trước các cờ mạnh như `has_weapon`. Vì vậy với k ≤ 20, F1 rất thấp (0.24–0.55). Đây là hạn chế của việc trộn hai kiểm định có thang khác nhau. Tuy nhiên ở k = 30–50, khi các cờ mạnh đã vào, ranking này đạt **F1 cao nhất 0.730 ± 0.025** (k = 50), cao hơn cả dùng toàn bộ 258 đặc trưng (0.688). Lý do: ~200 cột one-hot hiếm bị loại, giảm nhiễu cho các phép tách ngẫu nhiên của RF.
- **Phương pháp dựa trên mô hình hiệu quả ở k nhỏ.** GB đạt 0.698 chỉ với 20 đặc trưng, vì boosting tập trung vào đặc trưng mang tín hiệu "thật". RF importance tốt nhất ở k = 5 nhưng thiên lệch về biến liên tục nhiều điểm cắt (tọa độ, giờ) — một khuyết điểm đã biết của Gini importance. MI xếp đúng các cờ mạnh lên đầu (đồng thuận với χ²) và bão hòa ở k = 20.
- **Đồng thuận giữa các phương pháp.** MI, χ², GB đều đặt `has_weapon`, `Weapon_Used_Code_400` (vũ lực bằng tay chân), các mã MO và `Part 1-2` lên đầu. Điều này hợp lý về nghiệp vụ: có vũ khí gợi ý tội phạm bạo lực; `Part 1-2` là phân loại mức nghiêm trọng của FBI.
- **RFECV** tự chọn 33 đặc trưng với F1 = 0.691, ngang top-k của MI/RF/GB. Phương pháp này tránh phải tự chọn k, nhưng tốn chi phí tính toán lớn nhất (huấn luyện lại RF nhiều vòng × 5 fold). Đường cong RFECV khá phẳng từ ~30 đặc trưng trở lên.
- **PCA không phù hợp để chọn đặc trưng ở đây.** F1 tối đa chỉ 0.536 (k = 10), thấp hơn mọi phương pháp chọn đặc trưng. Có hai lý do: (1) PCA tối đa hóa phương sai chứ không phải khả năng phân lớp; các cờ hiếm nhưng mạnh có phương sai nhỏ nên bị bỏ; (2) thành phần chính trộn mọi đặc trưng, phá cấu trúc "ngưỡng trên từng biến" mà cây khai thác. F1 còn giảm khi k > 10, vì các thành phần sau chủ yếu là nhiễu của cột one-hot. Cần 221 thành phần cho 95% phương sai, chứng tỏ dữ liệu không có cấu trúc tuyến tính chiều thấp.
- **Trực quan hóa.** Silhouette âm ở cả hai phép chiếu 2D: các lớp chồng lấp mạnh. t-SNE (−0.13) tốt hơn PCA (−0.19), tạo được vài cụm cục bộ thuần lớp, nhưng phần lớn điểm trộn lẫn. Kết quả này phù hợp với F1-macro ≈ 0.73: phân lớp cần nhiều chiều phối hợp, không tách được trong 2D. UMAP không được dùng vì không nằm trong danh sách thư viện được phép.

**Lựa chọn: top-50 theo ANOVA+χ²** (`SEL_FEATURES`, F1 cao nhất). Nếu ưu tiên tập gọn, top-20 theo GB chỉ kém 0.03 F1 với số đặc trưng ít hơn 2.5 lần.

### 2.7. [Nâng cao] Mất cân bằng lớp

Tập train (80%, stratified) có tỉ lệ lớp lớn nhất/nhỏ nhất **65.3** (Property Crimes 9333 so với Other Crimes 143). Mô hình là Random Forest trên 50 đặc trưng đã chọn; đánh giá trên tập test 4000 dòng giữ phân phối gốc.

| Phương pháp | Precision-macro | Recall-macro | F1-macro | AUC-ROC (OvR) |
|---|---|---|---|---|
| Không resample | **0.832** | 0.691 | 0.722 | **0.988** |
| class_weight = balanced | 0.788 | **0.781** | **0.783** | 0.986 |
| Random Under-sampling | 0.643 | 0.771 | 0.660 | 0.975 |
| SMOTE | 0.788 | 0.745 | 0.762 | 0.984 |
| ADASYN | 0.777 | 0.740 | 0.755 | 0.983 |

| Recall theo lớp | Không | class_weight | RUS | SMOTE | ADASYN |
|---|---|---|---|---|---|
| Crimes against Persons | 0.422 | 0.644 | **0.800** | 0.578 | 0.533 |
| Crimes against Public Order | 0.754 | 0.771 | 0.572 | **0.793** | 0.765 |
| Fraud and White-Collar Crimes | 0.904 | **0.926** | 0.834 | 0.893 | 0.900 |
| Other Crimes | 0.111 | 0.417 | **0.611** | 0.278 | 0.306 |
| Property Crimes | **0.980** | 0.973 | 0.903 | 0.976 | 0.976 |
| Violent Crimes | **0.972** | 0.953 | 0.903 | 0.955 | 0.959 |

![Chỉ số macro và recall theo lớp](figures/tabular/imbalance_metrics.png)

**Thảo luận.**

- **Không resample:** precision cao nhưng mô hình gần như bỏ qua lớp hiếm. Recall của *Other Crimes* chỉ 0.11 (4/36 vụ trong test), *Crimes against Persons* 0.42.
- **RUS ở thái cực ngược lại.** Recall lớp hiếm cao nhất (0.80 và 0.61), nhưng train chỉ còn 143 mẫu/lớp: 98% dữ liệu Property Crimes bị bỏ. Precision-macro rơi xuống 0.64, F1-macro thấp nhất (0.66), và recall các lớp lớn cũng giảm (0.98 → 0.90), vì mô hình thiếu dữ liệu để học ranh giới.
- **SMOTE và ADASYN cân bằng hơn.** F1-macro tăng 0.03–0.04 so với không resample. ADASYN kém SMOTE một chút: nó tập trung sinh mẫu ở vùng biên, nơi các lớp chồng lấp mạnh (silhouette âm, 2.6), nên nhiều mẫu tổng hợp nằm sâu trong vùng của lớp khác và trở thành nhiễu.
- **class_weight tốt nhất** (F1-macro 0.783, recall-macro 0.781). Nó không sinh mẫu nhân tạo (không thêm nhiễu) và không bỏ dữ liệu thật; chỉ tăng trọng số lỗi của lớp hiếm trong tiêu chí tách của cây. Với dữ liệu có lớp chồng lấp, đây là lựa chọn rẻ và hiệu quả nhất.
- **AUC-ROC gần như không đổi** (0.975–0.988), và cao nhất khi *không* resample. Resampling chủ yếu dịch *ngưỡng quyết định* chứ không cải thiện khả năng xếp hạng xác suất của mô hình. Nếu chỉ nhìn AUC, ta sẽ kết luận sai rằng resampling vô ích. Vì vậy cần báo cáo đồng thời precision, recall và F1-macro.

**Vì sao không được resample trước khi chia train/test?**

1. **Rò rỉ thông tin.** Mẫu SMOTE là nội suy giữa các điểm thật. Nếu sinh trước khi chia, một điểm test có thể là "anh em" gần như trùng với một điểm train, và mô hình được đánh giá trên dữ liệu nó đã gần như thấy.
2. **Sai phân phối đánh giá.** Tập test phải phản ánh phân phối thực tế khi triển khai, tức vẫn mất cân bằng. Test đã cân bằng làm precision của lớp hiếm cao giả (vì có ít mẫu âm thật hơn).
3. **RUS trước khi chia** làm tập test mất phần lớn lớp đa số, nên đánh giá không còn đại diện.

Vì vậy notebook đặt resampler trong `imblearn.Pipeline`: nó chỉ tác động lên tập train (và lên fold train khi CV).

### 2.8. Tổng kết pipeline CrimeCast

| Bước | Lựa chọn | Bằng chứng định lượng |
|---|---|---|
| Làm sạch | Tọa độ 0 / tuổi ≤ 0 → NaN; bỏ cột trùng; thiếu mang ý nghĩa → nhãn/cờ | VIF 517, Pearson giả −0.999, Little's MCAR p ≈ 0 |
| Điền khuyết | kNN (k = 10) | NRMSE 0.878 (Mean 0.997) |
| Ngoại lai | Giữ dòng, cờ `is_outlier` (IForest 0.05 ∪ LOF 20), `log1p` độ trễ | Ngoại lai phụ thuộc lớp (χ² p ≈ 0); IQR bóp méo 6/6 phân phối |
| Chuẩn hóa | RobustScaler (Quantile-normal cho mô hình giả định chuẩn) | Scaler affine không đổi Levene giữa lớp |
| Mã hóa | Ordinal / Frequency (cây); Frequency (tuyến tính) | F1 0.693 / 0.690; VIF Frequency 36.9 so với Target 6e9 |
| Chọn đặc trưng | Top-50 ANOVA+χ² | F1 0.730 so với 0.688 khi dùng tất cả |
| Mất cân bằng | class_weight = balanced | F1-macro 0.783 so với 0.722 |

Dữ liệu sau xử lý: `data/processed/tabular/crimecast_processed.csv` (20000 × 50 đặc trưng + nhãn); tóm tắt các lựa chọn trong `pipeline_summary.json`.

**Hạn chế và hướng mở rộng.**

- Các thí nghiệm CV dùng tập con 8000 dòng để giới hạn thời gian chạy, nên độ lệch chuẩn F1 (≈ 0.03) khá lớn so với khác biệt giữa nhiều phương pháp.
- Điền khuyết và cờ ngoại lai được fit trên toàn tập trước khi chia train/test. Hai bước này không dùng nhãn nên không gây rò rỉ nhãn, nhưng triển khai chặt chẽ hơn nên đưa chúng vào `Pipeline`.
- Có thể khai thác thêm `Location` (chuỗi địa chỉ) và các mã MO ngoài top-20.

---

## Chương 3. Tiền xử lý dữ liệu ảnh thời tiết

*Đang thực hiện – xem [04_preprocessing_image](04_preprocessing_image.ipynb).*
