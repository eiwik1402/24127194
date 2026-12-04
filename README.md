# preprocessing
Đồ án cá nhân - Khai thác dữ liệu và ứng dụng - CSC14004

| | |
|---|---|
| **Sinh viên** | `<Họ và tên>` |
| **MSSV** | `<MSSV>` |
| **Book đã xuất bản** | https://eiwik1402.github.io/preprocessing/ |

Phân tích khám phá (EDA) và tiền xử lý cho hai tập dữ liệu: một tập dữ liệu bảng (CrimeCast) và một tập dữ liệu ảnh (Weather Dataset).

## 1. Nguồn dữ liệu

| Tập dữ liệu | Loại | Nguồn | Vị trí trong repo |
|---|---|---|---|
| **CrimeCast: Forecasting Crime Categories** | Bảng (CSV) | [Kaggle Competition](https://www.kaggle.com/competitions/crime-cast-forecasting-crime-categories) | `data/raw/tabular/CrimeCast.csv` (có sẵn) |
| **Weather Dataset** | Ảnh (JPG) | [Kaggle Dataset – jehanbhathena](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset) | `data/raw/images/` (không đưa lên git, ~627 MB) |

### 1.1. CrimeCast

- **20000 bản ghi, 22 thuộc tính** mô tả các vụ phạm tội ở Los Angeles: 9 thuộc tính số và 13 thuộc tính phân loại/chuỗi.
- **Nhãn:** `Crime_Category`, có 6 lớp và mất cân bằng mạnh (tỉ lệ giữa lớp lớn nhất và lớp nhỏ nhất ≈ 65).
- **Các nhóm thuộc tính chính:**

| Nhóm | Thuộc tính |
|---|---|
| Thời gian | `Date_Reported`, `Date_Occurred`, `Time_Occurred` (HHMM) |
| Vị trí | `Location`, `Cross_Street`, `Latitude`, `Longitude`, `Area_ID`, `Area_Name`, `Reporting_District_no` |
| Nạn nhân | `Victim_Age`, `Victim_Sex`, `Victim_Descent` |
| Vụ việc | `Part 1-2`, `Modus_Operandi`, `Premise_Code`/`Premise_Description`, `Weapon_Used_Code`/`Weapon_Description`, `Status`/`Status_Description` |

- Nhiều cột thiếu trên 5%, ví dụ `Cross_Street` 82.8%, `Weapon_Used_Code` 63.3%, `Modus_Operandi` 13.7%.

### 1.2. Weather Dataset

- **6862 ảnh, 11 lớp thời tiết:** `dew`, `fogsmog`, `frost`, `glaze`, `hail`, `lightning`, `rain`, `rainbow`, `rime`, `sandstorm`, `snow`.
- Kích thước ảnh không đồng nhất (từ 117×91 đến 4863×3174) và chế độ màu cũng vậy (RGB, L, RGBA, P).
- Cấu trúc thư mục sau khi giải nén:

```
data/raw/images/
├── dew/        *.jpg
├── fogsmog/    *.jpg
├── ...
└── snow/       *.jpg
```

## 2. Cấu trúc thư mục

```
preprocessing/
├── README.md
├── requirements.txt
├── .github/workflows/deploy-book.yml   # Tự build và xuất bản book lên GitHub Pages
├── book/
│   ├── 01_EDA_tabular.ipynb            # EDA dữ liệu bảng
│   ├── 02_preprocessing_tabular.ipynb  # Tiền xử lý dữ liệu bảng
│   ├── 03_EDA_image.ipynb              # EDA dữ liệu ảnh (tự tải ảnh nếu thiếu)
│   ├── 04_preprocessing_image.ipynb    # Tiền xử lý dữ liệu ảnh
│   ├── index.md                        # Trang mở đầu của book
│   ├── report.md                       # Báo cáo phân tích, so sánh, thảo luận
│   ├── myst.yml                        # Cấu hình Jupyter Book (mục lục, theme)
│   └── results/
│       ├── tabular/                    # Hình sinh từ notebook 01, 02
│       └── image/                      # Hình sinh từ notebook 03, 04
└── data/
    ├── raw/
    │   ├── tabular/CrimeCast.csv
    │   └── images/<lớp>/*.jpg          # không có trên git
    └── processed/
        ├── tabular/                    # train/test đã làm sạch và tiền xử lý
        └── images/                     # thống kê ảnh, danh sách ảnh trùng, weather_128.npz
```

## 3. Cài đặt môi trường

Yêu cầu Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

**API token Kaggle** (chỉ cần khi chưa có ảnh): vào Kaggle → Settings → *Create New Token*, rồi đặt file `kaggle.json` vào `~/.kaggle/` (Windows: `C:\Users\<tên>\.kaggle\`). Cũng có thể đặt hai biến môi trường `KAGGLE_USERNAME` và `KAGGLE_KEY`.

Thay vào đó, bạn có thể tải ảnh thủ công từ link Kaggle ở trên rồi giải nén vào `data/raw/images/` theo cấu trúc `<lớp>/*.jpg`.

## 4. Thứ tự chạy notebook

Các notebook trong `book/` chứa toàn bộ code, đồ thị và kết quả. Cần chạy **theo đúng thứ tự** dưới đây vì notebook sau dùng output của notebook trước. Chạy từ thư mục `book/`:

```bash
cd book
jupyter nbconvert --to notebook --execute --inplace 01_EDA_tabular.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_preprocessing_tabular.ipynb
jupyter nbconvert --to notebook --execute --inplace 03_EDA_image.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 04_preprocessing_image.ipynb
```

Cũng có thể mở từng notebook bằng Jupyter và chọn *Run All*. Mọi bước ngẫu nhiên đều dùng `RANDOM_STATE = 42`.

| # | Notebook | Đầu vào | Đầu ra |
|---|---|---|---|
| 1 | `01_EDA_tabular` | `data/raw/tabular/CrimeCast.csv` | `book/results/tabular/` |
| 2 | `02_preprocessing_tabular` | `data/raw/tabular/CrimeCast.csv` | `data/processed/tabular/*.csv`, `pipeline_summary.json` |
| 3 | `03_EDA_image` | `data/raw/images/` (tự tải nếu thiếu) | `data/processed/images/image_stats.csv`, `duplicates_to_remove.csv`, `book/results/image/` |
| 4 | `04_preprocessing_image` | ảnh gốc + 2 file CSV của notebook 03 | `data/processed/images/weather_128.npz`, `pipeline_summary.json` |

**Ghi chú:**
- Notebook 04 tạo file `data/processed/images/cache_rgb128.npz` để các lần chạy sau nhanh hơn. Xóa file này nếu muốn đọc lại ảnh từ đầu.
- Các file `.npz` không đưa lên git vì vượt giới hạn 100 MB của GitHub. Chạy lại notebook là tạo lại được.

## 5. Build và xuất bản book

Book dùng **Jupyter Book 2** (cần Node.js ≥ 22, đã có trong `requirements.txt`). Khi build, notebook **không** chạy lại: book hiển thị output đã lưu trong các file `.ipynb`, nên cần chạy notebook (mục 4) và lưu lại trước khi build.

Xem trước trên máy:

```bash
cd book
jupyter-book start          # mở http://localhost:3000
```

Build ra HTML tĩnh (kết quả ở `book/_build/html/`):

```bash
cd book
jupyter-book build --html
```

**Xuất bản:** workflow `.github/workflows/deploy-book.yml` tự build và đưa book lên GitHub Pages mỗi khi push lên nhánh `main`. Chỉ cần bật một lần: *Settings → Pages → Build and deployment → Source: **GitHub Actions***.

## 6. Báo cáo

Báo cáo nằm ở [`book/report.md`](book/report.md), gồm 2 chương:

1. **Phân tích so sánh:** bảng số liệu và biểu đồ đặt các kỹ thuật cạnh nhau, cho từng bước tiền xử lý của hai tập dữ liệu.
2. **Thảo luận:** các kết luận xuyên suốt, gồm cỡ hiệu ứng và p-value, tương tác giữa tiền xử lý và mô hình, hạn chế.

Lý thuyết, cài đặt và nhận xét chi tiết cho từng kỹ thuật nằm trong các notebook.
