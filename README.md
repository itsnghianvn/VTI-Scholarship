# Final_Project — Dự án Mô phỏng và Dự đoán Bất động sản 🏘️

**Mô tả ngắn:**
Dự án này trình bày một pipeline từ tạo/thu thập dữ liệu, phân tích khám phá, xây dựng và đánh giá mô hình dự đoán giá bất động sản, đến triển khai một ứng dụng minh họa (`app.py`). Các bước chính được tổ chức thành các notebook Jupyter trong thư mục gốc của dự án.

---

## 📁 Cấu trúc thư mục

- `1_Data_Generation.ipynb` — Thu thập và tiền xử lý dữ liệu.
- `2_Exploratory_Data_Analysis.ipynb` — Phân tích khám phá dữ liệu (visualization, thống kê).
- `3_Model_Building_and_Evaluation.ipynb` — Xây dựng, huấn luyện và đánh giá mô hình.
- `app.py` — Ứng dụng demo/triển khai model đã train bằng Streamlit.
- `requirements.txt` — Danh sách phụ thuộc Python.
- `data/` — Dữ liệu (`cleaned_data.csv`, `original_data.csv`, `sample_data.csv`, ...).
- `model/` — Mô hình đã lưu (ví dụ: `xgb_real_estate_model.pkl`).
- `gadm41_RUS_shp/` — Dữ liệu shapefile (nếu dùng bản đồ/visualization).

---

## 🚀 Hướng dẫn nhanh — Thiết lập và chạy

1. Tạo môi trường ảo (khuyến nghị):

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
# source venv/bin/activate
```

2. Cài đặt phụ thuộc:

```bash
pip install -r requirements.txt
```

3. Chạy các notebook theo thứ tự (1 → 2 → 3): mở `Jupyter Notebook` hoặc `JupyterLab` và thực thi từng bước.

4. Kiểm tra/khởi chạy ứng dụng demo:

```bash
python app.py
```

Lưu ý: nội dung cụ thể của `app.py` có thể yêu cầu biến môi trường hoặc tham số khác; hãy mở file để xem hướng dẫn chi tiết.

---

## 🗂️ Dữ liệu

- `data/original_data.csv` — Dữ liệu gốc (trước khi làm sạch).
- `data/sample_data.csv` — Bộ dữ liệu mẫu để thử nghiệm.
- `data/cleaned_data.csv` — Dữ liệu đã xử lý sẵn cho mô hình.
- `data/region_toa_do.csv` — Dữ liệu về tọa độ các khu vực.
---

## 🧠 Mô hình

- Mô hình đã huấn luyện được lưu trong `model/` (ví dụ `xgb_real_estate_model.pkl`).
- Để huấn luyện lại, chạy các cells trong `3_Model_Building_and_Evaluation.ipynb` và lưu mô hình bằng `joblib` hoặc `pickle` theo nhu cầu.

---

## ✅ Cách tái tạo kết quả

1. Thiết lập môi trường và cài đặt phụ thuộc.
2. Chạy `1_Data_Generation.ipynb` để sinh/chuẩn hoá dữ liệu.
3. Chạy `2_Exploratory_Data_Analysis.ipynb` để kiểm tra, phân tích khám phá dữ liệu.
4. Chạy `3_Model_Building_and_Evaluation.ipynb` để huấn luyện và đánh giá mô hình.
5. (Tùy chọn) Chạy `app.py` để phục vụ mô hình hoặc thử nghiệm giao diện.

---

## 📌 Gợi ý và Lưu ý

- Kiểm tra `requirements.txt` để biết phiên bản thư viện cụ thể.
- Nếu `model/*.pkl.bak` là bản sao lưu, đổi tên phù hợp (`.pkl`) trước khi load.
- Nếu bạn gặp lỗi khi chạy `app.py`, mở file để xem README nội bộ hoặc comments trong code.

---

## 🤝 Góp ý & Liên hệ
- Nhóm thực hiện: Nhóm 2 - Khóa học AI & Machine Learning - VTI Academy - Lớp AI 2503 HCM 
- Tác giả: 
+ Nguyễn Văn Nghĩa
+ Dương Đông Giáp
+ Nguyễn Đăng Trí
+ Mai Thu Thủy



