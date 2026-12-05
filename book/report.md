# Báo cáo: Phân tích so sánh và Thảo luận

Chi tiết cài đặt, kiểm định và nhận xét từng bước nằm trong 4 notebook. Báo cáo này chỉ đặt các kỹ thuật cạnh nhau để so sánh, rồi thảo luận các kết luận xuyên suốt. Mọi con số lấy từ đầu ra của notebook (tên biến trong ngoặc `...`); mức ý nghĩa $\alpha = 0.05$.

**Thiết lập đánh giá.**

| | CrimeCast (bảng) | Weather (ảnh) |
|---|---|---|
| Dữ liệu sau làm sạch | 20000 dòng, 6 lớp, IR ≈ 65 | 6380 ảnh (đã loại 482 ảnh trùng pHash), 11 lớp, IR = 5 |
| Chia tập | Tập huấn luyện 16000 / tập kiểm tra 4000 (phân tầng) | Tập huấn luyện 4083 / tập xác thực 1021 / tập kiểm tra 1276 (phân tầng) |
| Thước đo so sánh | CV F1-macro 5-fold (Random Forest) trên tập huấn luyện | F1-macro trên tập xác thực (PCA-100 kết hợp LR / k-NN) |
| Tập kiểm tra | dùng một lần ở bước cuối | dùng một lần ở bước cuối |

---

## Chương 1. Phân tích so sánh

### 1.1. Dữ liệu bảng – CrimeCast

#### Điền khuyết (10% MCAR nhân tạo, 3 hạt giống)

| Chiến lược | RMSE Lat | RMSE Lon | RMSE Age | NRMSE TB | Độ lệch chuẩn giữa hạt giống |
|---|---|---|---|---|---|
| kNN (k=10) | 0.079 | 0.063 | 16.11 | 0.896 | 0.009 |
| kNN (k=5) | 0.078 | 0.064 | 16.92 | 0.925 | 0.011 |
| MICE | 0.094 | 0.083 | 15.52 | 0.938 | 0.011 |
| kNN (k=3) | 0.079 | 0.066 | 17.71 | 0.961 | 0.014 |
| Trung bình / Trung vị / Yếu vị | 0.113 / 0.114 / 0.116 | 0.107 / 0.112 / 0.138 | 15.69 / 15.94 / 19.22 | 1.023 / 1.042 / 1.142 | ≤ 0.036 |

![NRMSE theo thuộc tính và chiến lược](results/tabular/imputation_nrmse.png)

- k-NN thắng nhờ tọa độ (RMSE Lon −41% so với Trung bình); MICE chỉ hơn ở các cột gần như không dự đoán được (NRMSE ≈ 1).
- KS giá trị điền so với thật (`Victim_Age`): kNN(10) p = 6.5e-31 ≫ Trung vị p = 2.7e-95, nên k-NN méo phân phối ít nhất. Chọn kNN (k = 10).

k-NN phù hợp khi giá trị thiếu suy ra được từ các cột liên quan, như tọa độ suy từ `Area_ID` và `Reporting_District_no`. MICE chỉ có lợi thế khi quan hệ giữa các cột gần tuyến tính, còn Trung bình / Trung vị chỉ nên dùng làm mốc hoặc khi cột thiếu không liên hệ với cột nào. Với CrimeCast, k-NN với k = 10 là phù hợp nhất: sai số thấp nhất, ổn định nhất giữa các hạt giống và làm méo phân phối ít nhất.

| Quan sát | Bằng chứng | Giải thích / hệ quả |
|---|---|---|
| Trung bình / Trung vị / Yếu vị chỉ là mức nền | NRMSE ≈ 1.02 / 1.04 / 1.14 | Không dùng thông tin từ cột khác; Yếu vị vô nghĩa với biến liên tục |
| k-NN tốt nhất ở tọa độ | RMSE Lat −30%, Lon −41% | `Area_ID` giải thích ~98% phương sai tọa độ (notebook 01, mục 2) |
| $k$ lớn ổn định hơn | NRMSE giảm từ 0.961 xuống 0.896; độ lệch chuẩn giảm từ 0.014 xuống 0.009 | Dữ liệu nhiễu: giảm phương sai lợi hơn tăng chệch |
| MICE thắng 3/5 cột nhưng thua tổng | lợi ≤ 1% so với Trung bình | Quan hệ mã khu vực – vị trí là phi tuyến |
| Giờ và độ trễ không dự đoán được | NRMSE ≈ 1 mọi phương pháp | Giới hạn của dữ liệu, không phải thuật toán |
| Mọi phương pháp "co" phân phối | KS bác bỏ; p(kNN) ≫ p(Trung vị) | k-NN méo ít nhất; Trung vị tạo gai tại trung vị |

#### Phát hiện ngoại lai (6 thuộc tính số, tập huấn luyện)

| Phương pháp | Tỉ lệ | # cột KS bác bỏ sau khi loại (/6) | Tỉ lệ ở Fraud | χ² ngoại lai ⟂ lớp |
|---|---|---|---|---|
| IQR | 21.62% | 5 | 66.9% | p ≈ 0 |
| Z-score (> 3) | 3.46% | 1 | – | – |
| IForest c = 0.01 / 0.05 / 0.1 | 1.0 / 5.0 / 10.0% | 0 / 1 / 6 | 20.8% (c = 0.05) | p = 3.0e-171 |
| LOF k = 10 / 20 / 50 | 0.56 / 0.59 / 0.38% | 0 / 0 / 0 | 2.1% (k = 20) | p = 2.3e-31 |
| DBSCAN | 6.46% | 1 | 41.0% | p ≈ 0 |

![Tỉ lệ phát hiện và Jaccard giữa các phương pháp](results/tabular/outlier_rates_jaccard.png)

- Càng gắn cờ nhiều, phân phối càng méo; ngoại lai phụ thuộc mạnh vào lớp, nên không xóa dòng mà thêm cờ `is_outlier` = IForest(0.05) ∪ LOF(20) (tập huấn luyện 5.27%, tập kiểm tra 5.32%).

IQR và Z-score chỉ phù hợp với thuộc tính một chiều, gần đối xứng. Với phân phối lệch phải như độ trễ báo cáo, IQR gắn cờ quá nhiều còn Z-score bị che lấp. Isolation Forest phù hợp để phát hiện ngoại lai toàn cục trên nhiều chiều với tỉ lệ kiểm soát được, trong khi LOF tốt hơn khi dữ liệu gồm nhiều cụm có mật độ khác nhau, như tọa độ theo khu vực. Với CrimeCast, kết hợp IForest (c = 0.05) và LOF (k = 20) thành một cờ, thay vì xóa dòng, là phù hợp nhất, vì ngoại lai tập trung ở một số lớp (Fraud) và mang thông tin nhãn.

| Phương pháp | Tỉ lệ gắn cờ | Nhận định |
|---|---|---|
| IQR | 21.6% | Gọi nhầm đuôi phải *tự nhiên* của `report_delay_days` là ngoại lai |
| Z-score | 3.5% | Bị *che lấp*: cực trị làm σ phình to |
| Isolation Forest | = `contamination` | Tỉ lệ là siêu tham số; c = 0.01 không đổi phân phối, c = 0.1 đổi cả 6 cột |
| LOF | < 0.6% | Bắt điểm lạc *cục bộ* (giữa các cụm), Jaccard thấp với nhóm khác |
| DBSCAN | 6.5% | Chồng với IForest/IQR; rất nhạy với eps |

#### Chuẩn hóa

| Bộ chuẩn hóa | Levene W giữa thuộc tính | Phương sai max/min | Levene giữa lớp, `Longitude` (p) | Độ lệch `log_report_delay` |
|---|---|---|---|---|
| Dữ liệu thô | 32000 | 1.4e7 | 1.4e-05 | 2.28 |
| MinMax | 1397 | 3.51 | 1.4e-05 | 2.28 |
| Z-score | 167 | 1.00 | 1.4e-05 | 2.28 |
| Robust | 321 | 3.66 | 1.4e-05 | 2.28 |
| Quantile-uniform | 837 | 1.82 | 1.6e-04 | ≈ 0 |
| Quantile-normal | 4992 | 9.24 | 0.138 | ≈ 0 |

![Biểu đồ violin sau các phép chuẩn hóa](results/tabular/scaling_violin.png)

- Bốn bộ chuẩn hóa affine cho p Levene giữa lớp giống hệt dữ liệu thô và không đổi độ lệch; chỉ Quantile thay đổi hình dạng. Chọn RobustScaler (dữ liệu không chuẩn, giữ ngoại lai).

Min-Max, Z-score và Robust chỉ đổi thang đo, nên phù hợp với mô hình nhạy với độ lớn (k-NN, LR) mà không thay đổi hình dạng phân phối. Robust tốt hơn Min-Max và Z-score khi dữ liệu có ngoại lai, vì trung vị và IQR không bị cực trị kéo lệch. Quantile-normal phù hợp khi mô hình giả định phân phối chuẩn (LDA, hồi quy tuyến tính) hoặc cần nén đuôi dài, nhưng tạo bậc ở các cột rời rạc. Với CrimeCast (không chuẩn, ngoại lai được giữ lại), RobustScaler là phù hợp nhất; với Random Forest ở bước cuối, mọi phép biến đổi đơn điệu cho kết quả như nhau.

| Phương pháp | Phương sai giữa thuộc tính | Levene giữa các lớp | Hình dạng phân phối |
|---|---|---|---|
| Dữ liệu thô | chênh $1.4\times10^7$ lần | bác bỏ | gốc |
| Min-Max / Robust | chênh 3.5–3.7 lần | giống hệt dữ liệu thô | giữ nguyên |
| Z-score | = 1 (W nhỏ nhất) | giống hệt dữ liệu thô | giữ nguyên |
| Quantile-normal | chênh 9.2 lần (W = 4992) | Thay đổi: `Longitude` p = 0.138, `Victim_Age` tệ hơn | đồng nhất nhưng tạo "bậc" ở cột rời rạc |

**Điểm chính:** phép biến đổi affine không sửa được dị phương sai giữa các lớp; đây là bản chất dữ liệu.

#### Mã hóa biến phân loại

| Bộ mã hóa | # đặc trưng | VIF max | # VIF > 10 | CV F1-macro |
|---|---|---|---|---|
| Ordinal | 38 | 8.9 | 1 | 0.680 ± 0.023 |
| Frequency | 38 | 36.5 | 2 | 0.678 ± 0.028 |
| Binary | 83 | 923 | 4 | 0.666 ± 0.020 |
| One-Hot | 220 | 946 | 9 | 0.660 ± 0.022 |
| Target (khớp chéo) | 73 | 6.6e9 | 40 | 0.642 ± 0.016 |
| *Target (ngây thơ, rò rỉ)* | – | – | – | *0.459 so với 0.415 khớp chéo (tập con)* |

- Chênh F1 giữa Ordinal/Frequency/Binary/One-Hot ≤ 0.02 ≈ 1 độ lệch chuẩn CV; Target thua rõ và gây đa cộng tuyến cực lớn. Chọn Ordinal.

Ordinal phù hợp với mô hình cây, vì cây chỉ tách theo ngưỡng nên thứ tự giả không gây hại. One-Hot phù hợp hơn với mô hình tuyến tính khi số mức ít, còn Binary và Frequency tốt hơn One-Hot khi thuộc tính có nhiều mức (> 20) vì giữ số chiều nhỏ. Target chỉ có lợi khi mỗi mức có đủ mẫu để ước lượng xác suất ổn định, và bắt buộc phải khớp chéo. Với CrimeCast và Random Forest, Ordinal là phù hợp nhất: F1 cao nhất, ít đặc trưng nhất và VIF thấp nhất.

| Bộ mã hóa | F1 (so với Ordinal) | Đa cộng tuyến | Ghi chú |
|---|---|---|---|
| Ordinal | tốt nhất | VIF max 8.9 | Cây không bị ảnh hưởng bởi thứ tự giả |
| Frequency, Binary, One-Hot | chênh ≤ 0.020 (≈ 1 độ lệch chuẩn CV) | One-Hot: Lat VIF 32, Lon 20; `Victim_Sex_U` ≡ `Victim_Descent_U` (VIF ≈ 930) | One-Hot cần 189 PC cho 95% phương sai |
| Target (khớp chéo) | −0.038 | VIF tới $6.6\times10^9$ (6 cột xác suất tổng = 1) | Nhiễu khớp chéo + làm trơn mất tín hiệu mức hiếm |
| Target (ngây thơ) | +0.044 so với khớp chéo | – | Rò rỉ dữ liệu: phần chênh là lạc quan giả, do đó bộ mã hóa phải nằm trong `Pipeline` |

#### Lựa chọn đặc trưng (CV F1-macro theo số đặc trưng k, xếp hạng lại trong từng fold)

| k | ANOVA+χ² | MI | RF | GB |
|---|---|---|---|---|
| 10 | 0.486 | 0.570 | 0.530 | 0.556 |
| 20 | 0.608 | 0.652 | 0.643 | 0.685 |
| 50 | 0.699 ± 0.024 | 0.679 | 0.662 | 0.680 |
| 220 (tất cả) | 0.669 | 0.667 | 0.677 | 0.670 |

Xếp hạng chỉ dùng phần tập huấn luyện của mỗi fold nên không rò rỉ. So với cách xếp hạng một lần trên toàn tập rồi mới CV, chênh lệch trung bình là −0.001; lớn nhất là +0.042 (ANOVA+χ², k = 20). Như vậy kết luận không đổi.

RFECV: 176 đặc trưng, F1 = 0.669. PCA + RF: tốt nhất 0.531 (k = 10).

![F1 theo số đặc trưng và RFECV](results/tabular/fs_f1_vs_k.png)

- Chọn top-50 ANOVA+χ² (+0.030 so với dùng tất cả). GB tốt nhất khi cần tập gọn (k = 20).

Lọc thống kê (ANOVA, χ²) phù hợp khi cần tập đặc trưng cỡ vừa và tính nhanh, nhưng kém khi chỉ giữ rất ít đặc trưng. Độ quan trọng từ GB hoặc MI tốt hơn khi cần tập rất gọn (k ≤ 20), vì nắm được tương tác và quan hệ phi tuyến. RFECV phù hợp khi đường cong F1 có điểm tối ưu rõ; ở đây đường cong phẳng nên nó giữ gần hết đặc trưng. PCA chỉ phù hợp để giảm chiều cho mô hình tuyến tính hoặc để trực quan hóa, không phù hợp làm bước chọn đặc trưng cho mô hình cây. Với CrimeCast, top-50 theo ANOVA + χ² là phù hợp nhất; nếu ưu tiên tập gọn, top-20 theo GB là lựa chọn thay thế tốt.

| Phương pháp | F1 tốt nhất | Nhận định |
|---|---|---|
| ANOVA + χ² | 0.699 (k = 50) | Kém ở k ≤ 20 do gộp giá trị p hai thang khác nhau |
| Độ quan trọng GB | 0.685 (k = 20) | Hiệu quả nhất ở k nhỏ |
| Độ quan trọng RF | tốt ở k = 5 | Thiên lệch về biến liên tục (Gini) |
| MI | – | Đồng thuận với χ²: `has_weapon`, `Weapon_Used_Code_400`, mã MO |
| RFECV | 0.669 (176 đặc trưng) | Đường cong phẳng, điểm tối ưu không ổn định, tốn kém |
| PCA | 0.531 (k = 10) | Tối đa phương sai, không phải khả năng phân lớp |
| Toàn bộ 220 đặc trưng | 0.669–0.677 | ~170 cột one-hot hiếm gây nhiễu |

**Điểm chính:** với n = 16000, giá trị p không phân biệt được đặc trưng mạnh/yếu; `time_cos` (F = 59) ≫ `time_sin` (F = 6.8) – tội phạm khác nhau theo ngày/đêm. Silhouette 2D âm (t-SNE −0.09, PCA −0.17): các lớp chồng lấp.

#### Mất cân bằng lớp (tập kiểm tra 4000 dòng, chưa tái cân bằng)

| Phương pháp | Precision | Recall | F1-macro | AUC | Recall `Other Crimes` |
|---|---|---|---|---|---|
| Không lấy mẫu lại | 0.850 | 0.603 | 0.632 | 0.971 | 0.028 |
| class_weight | 0.680 | 0.703 | 0.691 | 0.969 | 0.306 |
| SMOTE | 0.681 | 0.700 | 0.689 | 0.967 | 0.333 |
| ADASYN | 0.674 | 0.685 | 0.678 | 0.962 | 0.278 |
| RUS | 0.568 | 0.728 | 0.593 | 0.950 | 0.583 |

![Chỉ số macro và recall theo lớp](results/tabular/imbalance_metrics.png)

class_weight phù hợp khi mô hình hỗ trợ trọng số lớp, vì không thêm hay bỏ mẫu nào. SMOTE cho kết quả tương đương và phù hợp hơn với mô hình không hỗ trợ trọng số. RUS chỉ nên dùng khi ưu tiên recall của lớp hiếm hơn hiệu năng chung, hoặc khi dữ liệu quá lớn; ADASYN kém hơn SMOTE khi các lớp chồng lấp mạnh. Với CrimeCast (IR ≈ 65), class_weight là phù hợp nhất: F1-macro cao nhất và tăng recall của `Other Crimes` từ 0.028 lên 0.306.

| Chiến lược | F1-macro | Ưu điểm | Nhược điểm |
|---|---|---|---|
| Không lấy mẫu lại | thấp | AUC cao nhất | Recall Other Crimes 0.028, Crimes against Persons 0.31 |
| RUS | 0.59 | Recall lớp hiếm cao nhất (0.78; 0.58) | Bỏ 98% Property Crimes, precision-macro 0.57 |
| SMOTE | 0.689 | +0.05–0.06 so với không lấy mẫu lại | Sinh mẫu nhân tạo |
| ADASYN | < SMOTE | – | Sinh mẫu ở vùng chồng lấp nên gây nhiễu |
| class_weight | 0.691 | Không thêm nhiễu, không bỏ dữ liệu | Chênh SMOTE rất nhỏ |

- AUC gần như không đổi (0.950–0.971): lấy mẫu lại dịch *ngưỡng*, không cải thiện xếp hạng, nên phải báo cáo cả precision/recall/F1.
- Khi còn `Part 1-2`, `Status`: F1 = 0.783; giảm ~0.09 là phần đến từ rò rỉ.
- **Không lấy mẫu lại trước khi chia tập**: (1) mẫu SMOTE rò sang tập kiểm tra; (2) tập kiểm tra phải giữ phân phối thực; (3) RUS làm tập kiểm tra mất lớp đa số. Vì vậy bộ lấy mẫu lại đặt trong `imblearn.Pipeline`.

### 1.2. Dữ liệu ảnh – Weather

#### Kích thước ảnh (một lần chia tập xác thực)

| Kích thước | SSIM | PSNR (dB) | LR F1 | kNN F1 | Thời gian (s) |
|---|---|---|---|---|---|
| 16 | 0.571 | 22.9 | 0.508 | 0.414 | 1.2 |
| 32 (mốc cơ sở) | 0.633 | 24.9 | 0.501 | 0.404 | 1.2 |
| 64 | 0.759 | 27.7 | 0.509 | 0.399 | 2.9 |
| 128 | 0.907 | 32.0 | 0.508 | 0.403 | 18.3 |

![SSIM và PSNR theo kích thước](results/image/resize_ssim_psnr.png)

- SSIM tăng từ 0.57 lên 0.91 nhưng F1 chỉ dao động 0.501–0.509 (sai số tập xác thực ≈ ±0.016).

Kích thước lớn (128 px) phù hợp khi mô hình khai thác được kết cấu tinh, như CNN, và với các lớp phân biệt bằng kết cấu (`frost`, `glaze`). Kích thước nhỏ (16–32 px) đủ cho mô hình dựa trên màu và độ sáng tổng thể như PCA + LR, và nhanh hơn nhiều. Với bộ phân loại tuyến tính dùng trong đồ án, 32 px là phù hợp nhất: F1 tương đương 128 px nhưng thời gian ít hơn khoảng 15 lần.

| Quan sát | Bằng chứng | Giải thích / hệ quả |
|---|---|---|
| Mất thông tin tăng đều khi thu nhỏ | SSIM từ 0.57 lên 0.91; PSNR +2 dB/bậc | Chưa bão hòa ở 128 px |
| Lớp kết cấu mất nhiều nhất | SSIM@32: `frost` 0.39, `glaze` 0.47 so với `fogsmog` 0.88 | Thông tin nằm ở kết cấu tinh |
| SSIM giảm nhưng F1 không đổi | F1 LR 0.501–0.509 (sai số ≈ 0.016) | PCA-100 + LR chỉ dùng tần số thấp; CNN sẽ cần ảnh lớn |

#### Không gian màu (một lần chia tập xác thực)

| Không gian | EV(50) | LR F1 | kNN F1 |
|---|---|---|---|
| RGB | 0.834 | 0.501 | 0.404 |
| Gray | 0.839 | 0.316 (−0.19) | 0.242 |
| HSV | 0.771 | 0.502 | 0.473 |
| LAB | 0.830 | 0.514 | 0.409 |
| YCrCb | 0.831 | 0.514 | 0.411 |

![phương sai giải thích và F1 theo không gian màu](results/image/colorspace_ev_f1.png)

Ảnh xám chỉ phù hợp khi bài toán dựa vào hình dạng và kết cấu; với ảnh thời tiết, màu là tín hiệu chính nên bỏ màu làm F1 giảm mạnh. HSV phù hợp với mô hình dựa trên khoảng cách như k-NN vì tách sắc độ khỏi độ sáng, trong khi RGB, LAB và YCrCb cho kết quả tương đương với mô hình tuyến tính. Với Weather và LR, RGB là đủ (LAB, YCrCb không hơn có ý nghĩa qua 5 lần chia); nếu dùng k-NN, HSV là phù hợp nhất.

| Không gian | EV(50) | F1 LR | F1 k-NN | Nhận định |
|---|---|---|---|---|
| Gray | 0.839 (cao nhất) | 0.316 (−0.19) | – | Mất sắc độ, cho thấy màu là tín hiệu chính |
| RGB | ≈ 0.85 | Mốc | Mốc | Độ sáng trộn vào cả 3 kênh |
| HSV | 0.771 (thấp nhất) | – | 0.473 (+0.07) | Hue nhiễu cho PCA nhưng tách màu khỏi độ sáng cho k-NN |
| LAB / YCrCb | sắc độ 0.92–0.94 | +0.013 | – | Sắc độ dễ nén; mức tăng nằm trong sai số tập xác thực |

**Điểm chính:** EV đo khả năng nén, không đo thông tin phân lớp.

#### Chuẩn hóa (một lần chia tập xác thực)

| Phương pháp | LR F1 | kNN F1 | KS hình dạng (p, R/G/B) |
|---|---|---|---|
| Min-Max [0, 1] | 0.501 | 0.404 | 0.75 / 0.64 / 0.69 |
| Min-Max [−1, 1] | 0.500 | 0.404 | như trên |
| Z-score toàn tập | 0.500 | 0.404 | như trên |
| Z-score theo kênh | 0.502 | 0.410 | như trên |
| *Z-score theo từng ảnh* | 0.476 | 0.471 | – |

KS thô (trước so với sau): D ≈ 0.99, p = 0 với cả 4 phương pháp; tập huấn luyện so với tập kiểm tra sau chuẩn hóa: D ≤ 0.018.

![KDE điểm ảnh trước và sau chuẩn hóa](results/image/normalization_kde.png)

Min-Max và Z-score toàn tập cho kết quả như nhau vì đều là biến đổi affine chung cho mọi điểm ảnh. Z-score theo kênh hữu ích hơn khi các kênh có thang đo khác nhau, và là lựa chọn chuẩn cho mạng nơ-ron. Chuẩn hóa theo từng ảnh phù hợp khi độ sáng là nhiễu cần loại (điều kiện chụp khác nhau) và với mô hình dựa trên khoảng cách, nhưng có hại khi độ sáng là tín hiệu phân lớp. Với Weather và LR, Min-Max [0, 1] là đủ; Z-score theo từng ảnh chỉ nên dùng nếu chọn k-NN.

| Phương pháp | F1 LR | F1 k-NN | Nhận định |
|---|---|---|---|
| Min-Max, Z-score toàn tập | 0.500 | Mốc | Cùng dạng $ax+b$ nên kết quả giống hệt |
| Z-score theo kênh | 0.502 | +0.006 | Duy nhất đổi tỉ lệ giữa các kênh |
| Chuẩn hóa theo từng ảnh | −0.026 | +0.068 | Xóa độ sáng: hại LR, giúp k-NN |

- KS "thô" luôn bác bỏ ($D \approx 1$, do đổi thang đo) – tầm thường; KS hình dạng p ≈ 0.64–0.75, nên không méo phân phối.
- Tập huấn luyện so với tập kiểm tra: $D$ = 0.018 (p = 0.002) – có ý nghĩa thống kê nhưng không có ý nghĩa thực tế.

#### Tăng cường dữ liệu

| Thước đo | Giá trị |
|---|---|
| k-NN phân biệt gốc / bản tăng cường | Độ chính xác 0.515 (ngẫu nhiên 0.5) |
| KS độ sáng / độ tương phản | p = 0.98 / p = 0.008 (D = 0.074) |
| F1 LR (gốc / ×2 / ×3) | 0.501 / 0.507 / 0.513 |
| F1 k-NN (gốc / ×2 / ×3) | 0.404 / 0.385 / 0.412 |

![t-SNE tập gốc và tập tăng cường](results/image/augmentation_tsne.png)

Tăng cường dữ liệu phù hợp với mô hình nhiều tham số, dễ quá khớp như CNN, hoặc khi tập huấn luyện nhỏ. Với PCA + LR mức tăng nhỏ, còn với k-NN các bản sao gần nhau có thể làm giảm hiệu năng. Lật ngang, xoay nhẹ và cắt ngẫu nhiên phù hợp với ảnh thời tiết; lật dọc và nhiễu mạnh không phù hợp vì tạo ảnh phi thực tế. Với Weather và bộ phân loại tuyến tính, không tăng cường là phù hợp, vì mức tăng không có ý nghĩa qua 5 lần chia (×2: p = 0.12).

| Quan sát | Bằng chứng | Giải thích / hệ quả |
|---|---|---|
| Giữ phân phối toàn cục | Bộ phân loại hai mẫu 0.515; dịch ≈ 0.80 đơn vị t-SNE | Tạo biến thể lân cận, không tạo ảnh lạ |
| An toàn cho độ sáng | KS p = 0.98 | – |
| Tương phản lệch nhẹ | $D$ = 0.074 | Không nên tăng σ nhiễu |
| Cấu trúc lớp không đổi | Silhouette ≈ −0.02 cả hai | – |
| LR nhỉnh hơn, k-NN thì không (một lần chia) | LR +0.006 / +0.011; k-NN ×2 −0.019 | Bản sao cùng ảnh chiếm chỗ láng giềng |
| Lật dọc | – | Không thực tế (trời luôn ở trên), nên bỏ |

#### PCA và phát hiện cạnh

| PCA (toàn bộ 6380 ảnh, 64 px, 12288 chiều) | 90% | 95% | 99% |
|---|---|---|---|
| Số thành phần | 175 | 518 | 1783 |

Silhouette theo lớp: PCA-2D −0.124, PCA-50D −0.035, t-SNE −0.095.

![PCA và t-SNE 2D theo lớp](results/image/pca_tsne_2d.png)

| Cấu hình cạnh | ρ TB | F (ANOVA) | η² | Kruskal H |
|---|---|---|---|---|
| Sobel 5×5, T = 600 | 0.438 | 794.0 | 0.609 | 3127 |
| Canny 50/150 | 0.169 | 750.2 | 0.596 | 3113 |
| Prewitt, T = 60 | 0.298 | 690.4 | 0.575 | 3187 |
| Canny 100/200 | 0.129 | 637.1 | 0.556 | 3121 |
| Sobel 3×3, T = 100 | 0.248 | 631.6 | 0.554 | 3167 |
| Prewitt, T = 120 | 0.138 | 478.2 | 0.484 | 3018 |

LR chỉ trên 6 mật độ cạnh: F1 = 0.341 (ngẫu nhiên 0.091).

![Mật độ cạnh theo lớp](results/image/edge_density_box.png)

PCA phù hợp để nén ảnh trước mô hình tuyến tính: 175 thành phần (1.4% số chiều) đã giữ 90% phương sai. Tuy nhiên silhouette âm ở mọi biểu diễn cho thấy PCA trên điểm ảnh thô không tách được các lớp thời tiết. Thông tin cạnh tách tốt nhóm lớp có kết cấu (`frost`, `glaze`, `hail`, `rime`) khỏi nhóm mịn (`fogsmog`, `sandstorm`, `rainbow`, `lightning`) với cỡ hiệu ứng lớn (η² ≈ 0.5–0.6), nhưng chưa đủ để phân loại một mình. Với tập dữ liệu này, Sobel 5×5 (T = 600) và Canny 50/150 là các cấu hình phù hợp nhất (η² cao nhất), và mật độ cạnh nên được ghép với đặc trưng màu thay vì dùng riêng.

#### Độ ổn định qua 5 lần chia và kết quả tập kiểm tra

![ΔF1 so với mốc cơ sở của từng kỹ thuật (một lần chia)](results/image/ablation_summary.png)

Các bảng trên chỉ dùng một lần chia tập xác thực. Vì vậy mỗi lựa chọn được chạy lại trên 5 lần chia tập huấn luyện/tập xác thực (hạt giống 0–4), kèm kiểm định t cặp so với mốc cơ sở:

| Lựa chọn tốt nhất theo trục | LR F1 (TB ± độ lệch chuẩn) | ΔF1 LR | p | ΔF1 k-NN | p |
|---|---|---|---|---|---|
| Mốc cơ sở (32 px, RGB, Min-Max, không tăng cường) | 0.503 ± 0.009 | – | – | – | – |
| Kích thước 128 px | 0.503 ± 0.011 | −0.000 | 0.95 | +0.002 | 0.45 |
| Không gian màu HSV | 0.506 ± 0.008 | +0.003 | 0.54 | +0.062 | 0.004 |
| Không gian màu LAB | 0.505 ± 0.006 | +0.002 | 0.62 | +0.007 | 0.03 |
| Z-score theo kênh | 0.499 ± 0.008 | −0.004 | 0.01 | −0.003 | 0.03 |
| Z-score theo từng ảnh | 0.485 ± 0.003 | −0.018 | 0.03 | +0.074 | < 0.001 |
| Tăng cường dữ liệu ×2 | 0.511 ± 0.011 | +0.008 | 0.12 | −0.011 | 0.16 |

Không lựa chọn nào cải thiện F1 của LR một cách có ý nghĩa (p < 0.05). Quy trình cuối vì thế giữ các giá trị mặc định của mốc cơ sở. Đó là lựa chọn mặc định, không phải cấu hình tối ưu đã được chứng minh. Các lựa chọn 128 px / LAB / tăng cường ×3 trước đây chỉ thắng ở một lần chia và không lặp lại được.

Với Weather và bộ phân loại PCA + LR, cấu hình mốc cơ sở (32 px, RGB, Min-Max, không tăng cường) là phù hợp: rẻ nhất và không kém có ý nghĩa so với lựa chọn nào khác. Nếu dùng k-NN, HSV kết hợp chuẩn hóa theo từng ảnh sẽ phù hợp hơn.

| Tập kiểm tra (1276 ảnh) | Độ chính xác LR | LR F1 | Độ chính xác kNN | kNN F1 |
|---|---|---|---|---|
| Quy trình cuối = mốc cơ sở (32 px, RGB, Min-Max, không tăng cường) | 0.512 | 0.495 | 0.428 | 0.388 |

| Kết luận | Bằng chứng |
|---|---|
| Các lợi ích ở một lần chia không lặp lại | 128 px / LAB / tăng cường ×3 thắng ở một lần chia nhưng p > 0.1 qua 5 lần chia; tập kiểm tra 0.495 so với tập xác thực 0.503 ± 0.009 |
| Hai quyết định quan trọng nhất | Giữ màu (bỏ màu −0.19 F1); loại trùng trước khi chia tập |
| Tiền xử lý tương tác với mô hình | Chuẩn hóa theo ảnh/HSV giúp k-NN có ý nghĩa, nhưng không giúp LR |
| Tín hiệu phân lớp | Độ sáng/tương phản và kết cấu (η² ≈ 0.6) |

---

## Chương 2. Thảo luận

### 2.1. Kỹ thuật nào thật sự tạo khác biệt?

| Kết luận | Bằng chứng | Hệ quả |
|---|---|---|
| Ít quyết định có tác động lớn, phần lớn nằm trong sai số | Ảnh: qua 5 lần chia, không lựa chọn nào tăng F1 của LR có ý nghĩa; chỉ Gray (−0.18) rõ rệt. Bảng: 4/5 bộ mã hóa chênh ≤ 1 độ lệch chuẩn CV | Báo cáo kèm độ lệch chuẩn; giữ mặc định khi không có ý nghĩa |
| Làm sạch và chống rò rỉ quan trọng hơn chọn thuật toán | Bỏ `Part 1-2`, `Status`: F1 từ 0.783 xuống 0.691; Target ngây thơ cao giả 0.044 | Mọi bước có khớp nằm trong `Pipeline`, khớp trên tập huấn luyện |
| Xử lý mất cân bằng thay đổi *ngưỡng*, không thay đổi *xếp hạng* | AUC 0.950–0.971 gần như không đổi, F1-macro 0.593–0.691 | Phải đọc precision/recall/F1, không chỉ AUC |

### 2.2. Giá trị p với cỡ mẫu lớn và cỡ hiệu ứng

| Trường hợp | Giá trị p | Cỡ hiệu ứng | Diễn giải |
|---|---|---|---|
| Tập huấn luyện so với tập kiểm tra điểm ảnh (KS, kênh R) | 0.002 | D = 0.018 | Có ý nghĩa thống kê, không có ý nghĩa thực tế |
| KS "thô" trước/sau chuẩn hóa ảnh | 0 | D ≈ 0.99 | Tầm thường: chỉ do đổi thang đo |
| Mật độ cạnh giữa 11 lớp | ≈ 0 | η² = 0.48–0.61 | Hiệu ứng thật, rất lớn |
| Ngoại lai ⟂ lớp (IQR) | ≈ 0 | Fraud 66.9% so với Other Crimes 12.6% | Ngoại lai mang thông tin nhãn |

Với n hàng chục nghìn, gần như mọi kiểm định đều bác bỏ $H_0$; quyết định dựa trên D, η², tỉ lệ và F1.

### 2.3. Tiền xử lý tương tác với mô hình

| Kỹ thuật | Tác động lên LR / RF | Tác động lên k-NN | Lý do |
|---|---|---|---|
| HSV | +0.003 (p = 0.54) | +0.062 (p = 0.004) | Euclid trong HSV tách màu khỏi độ sáng |
| Chuẩn hóa từng ảnh | −0.018 (p = 0.03) | +0.074 (p < 0.001) | Xóa độ sáng: mất tín hiệu với LR, bớt lấn át cấu trúc với k-NN |
| Tăng cường dữ liệu ×2 | +0.008 (p = 0.12) | −0.011 (p = 0.16) | Bản sao cùng ảnh chiếm chỗ láng giềng |
| Bộ chuẩn hóa affine (bảng) | không đổi với cây | – | Cây bất biến với biến đổi đơn điệu |

Số liệu trên là trung bình 5 lần chia. Không có "quy trình tốt nhất" tách rời khỏi mô hình: nếu dùng k-NN, HSV và chuẩn hóa từng ảnh là cải thiện thật, nhưng với LR thì không.

### 2.4. Hạn chế và hướng mở rộng

| Hạn chế | Bằng chứng | Hướng mở rộng |
|---|---|---|
| Trần của điểm ảnh + mô hình tuyến tính | Silhouette âm mọi biểu diễn; F1 ≈ 0.5 | Ghép mật độ cạnh (F1 riêng 0.341) / HOG với màu; CNN trên ảnh độ phân giải cao hơn |
| Ít lần lặp; CV trên tập con 8000 dòng | Ảnh: 5 lần chia (df = 4), độ mạnh kiểm định thấp; bảng: độ lệch chuẩn F1 ≈ 0.02–0.03 | Tăng số lần lặp / k-fold lặp lại trên toàn tập |
| Lớp hiếm có ít mẫu tập kiểm tra | `Other Crimes`: 36 mẫu, mỗi mẫu ≈ 2.8 điểm recall | Báo cáo khoảng tin cậy |
| Thí nghiệm điền khuyết giả định MCAR | Kiểm định MCAR của Little bác bỏ MCAR (χ² = 13747.9) | Mô phỏng MAR theo cơ chế thật |
| Thay đổi kích thước vuông làm méo ảnh | Kích thước gốc từ 117×91 đến 4863×3174 | So sánh cắt phần giữa / đệm viền |
| Nhiễu nhãn giữa `rime` / `glaze` / `frost` | Các lớp này nhầm lẫn nhiều nhất | Gán nhãn lại hoặc gộp lớp |
