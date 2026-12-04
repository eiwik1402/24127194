# Tiền xử lý dữ liệu – CrimeCast & Weather

## 1. Tổng quan

Đồ án cá nhân môn **Khai thác dữ liệu và ứng dụng (CSC14004)**. Đồ án gồm phân tích khám phá (EDA), thiết kế pipeline tiền xử lý và đánh giá định lượng tác động của từng kỹ thuật trên hai loại dữ liệu:

- **Phần (a) – dữ liệu bảng (CrimeCast):** kiểm định phân phối, tương quan, giá trị thiếu (Little's MCAR), điền khuyết, ngoại lai, chuẩn hóa, mã hóa, chọn đặc trưng, mất cân bằng lớp.
- **Phần (b) – dữ liệu ảnh (Weather):** phân phối pixel, mất cân bằng lớp, ảnh trùng (pHash), độ sáng/tương phản, resize (SSIM/PSNR), không gian màu, chuẩn hóa, augmentation, PCA, phát hiện cạnh, ablation study.

Toàn bộ nội dung được trình bày dưới dạng **Jupyter Book**: https://eiwik1402.github.io/preprocessing/

| Thành phần | Nội dung |
|---|---|
| `book/01_EDA_tabular.ipynb`, `book/02_preprocessing_tabular.ipynb` | Phần (a): EDA và tiền xử lý |
| `book/03_EDA_image.ipynb`, `book/04_preprocessing_image.ipynb` | Phần (b): EDA và tiền xử lý |
| `book/report.md` | Báo cáo: phân tích so sánh và thảo luận |
| `book/results/` | Hình do các notebook sinh ra |
| `data/processed/` | Dữ liệu sau tiền xử lý và tóm tắt pipeline (`pipeline_summary.json`) |

## 2. Thông tin sinh viên

| | |
|---|---|
| **Họ và tên** | Hoàng Trung Kiên |
| **MSSV** | `<MSSV>` |

## 3. Mô tả dữ liệu

### 3.1. CrimeCast (dữ liệu bảng)

- **20000 bản ghi, 22 thuộc tính** mô tả các vụ phạm tội ở Los Angeles (9 số, 13 phân loại/chuỗi).
- **Nhãn:** `Crime_Category`, 6 lớp, mất cân bằng mạnh (lớp lớn nhất / nhỏ nhất ≈ 65).
- **Nhóm thuộc tính:** thời gian (`Date_Reported`, `Date_Occurred`, `Time_Occurred`), vị trí (`Latitude`, `Longitude`, `Area_ID`, `Reporting_District_no`, …), nạn nhân (`Victim_Age`, `Victim_Sex`, `Victim_Descent`), vụ việc (`Modus_Operandi`, `Premise_Code`, `Weapon_Used_Code`, `Status`, …).
- Nhiều cột thiếu trên 5%, ví dụ `Cross_Street` 82.8%, `Weapon_Used_Code` 63.3%, `Modus_Operandi` 13.7%.

### 3.2. Weather Dataset (dữ liệu ảnh)

- **6862 ảnh, 11 lớp:** `dew`, `fogsmog`, `frost`, `glaze`, `hail`, `lightning`, `rain`, `rainbow`, `rime`, `sandstorm`, `snow` (imbalance ratio = 5).
- Kích thước (117×91 đến 4863×3174) và chế độ màu (RGB, L, RGBA, P) không đồng nhất; 7.02% ảnh trùng hoặc gần trùng (loại bằng pHash, còn 6380 ảnh).

## 4. Link dữ liệu

| Tập dữ liệu | Nguồn | Vị trí trong repo |
|---|---|---|
| CrimeCast: Forecasting Crime Categories | https://www.kaggle.com/competitions/crime-cast-forecasting-crime-categories | `data/raw/tabular/CrimeCast.csv` (có sẵn) |
| Weather Dataset | https://www.kaggle.com/datasets/jehanbhathena/weather-dataset | `data/raw/images/<lớp>/*.jpg` (~627 MB, không đưa lên git) |

Ảnh được notebook 03 **tự tải** qua Kaggle API nếu chưa có. Cần API token: Kaggle → Settings → *Create New Token*, đặt `kaggle.json` vào `~/.kaggle/` (Windows: `C:\Users\<tên>\.kaggle\`), hoặc đặt biến môi trường `KAGGLE_USERNAME`, `KAGGLE_KEY`. Cũng có thể tải thủ công từ link trên rồi giải nén vào `data/raw/images/`.

## 5. Hướng dẫn chạy và build

### 5.1. Cài đặt môi trường

Yêu cầu Python 3.12 và Node.js ≥ 22 (cho Jupyter Book).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

### 5.2. Chạy notebook

Chạy **theo thứ tự** từ thư mục `book/` (notebook sau dùng output của notebook trước):

```bash
cd book
jupyter nbconvert --to notebook --execute --inplace 01_EDA_tabular.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_preprocessing_tabular.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_EDA_image.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 04_preprocessing_image.ipynb
```

Hoặc mở từng notebook và chọn *Run All*. Mọi bước ngẫu nhiên dùng `RANDOM_STATE = 42`.

| Notebook | Đầu vào | Đầu ra |
|---|---|---|
| `01_EDA_tabular` | `data/raw/tabular/CrimeCast.csv` | `book/results/tabular/` |
| `02_preprocessing_tabular` | `data/raw/tabular/CrimeCast.csv` | `data/processed/tabular/*.csv`, `pipeline_summary.json` |
| `03_EDA_image` | `data/raw/images/` (tự tải nếu thiếu) | `data/processed/images/image_stats.csv`, `duplicates_to_remove.csv`, `book/results/image/` |
| `04_preprocessing_image` | ảnh gốc + 2 file CSV của notebook 03 | `data/processed/images/weather_32.npz`, `pipeline_summary.json` |

Các file `.npz` (gồm cache `cache_rgb128.npz`) không đưa lên git vì quá lớn; chạy lại notebook là tạo lại được.

### 5.3. Build và xuất bản book

Khi build, notebook **không** chạy lại: book hiển thị output đã lưu trong `.ipynb`.

```bash
cd book
jupyter-book start          # xem trước tại http://localhost:3000
jupyter-book build --html   # HTML tĩnh ở book/_build/html/
```

Workflow `.github/workflows/deploy-book.yml` tự build và xuất bản lên GitHub Pages mỗi khi push lên `main` (bật một lần: *Settings → Pages → Source: GitHub Actions*).
