import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime

# --- 1. CẤU HÌNH TRANG ---
st.set_page_config(
    page_title="Dự đoán Giá Nhà Nga",
    page_icon="🏠",
    layout="wide"
)

# --- 2. LOAD MÔ HÌNH ---
@st.cache_resource
def load_model():
    # SỬA ĐƯỜNG DẪN CỦA BẠN NẾU CẦN
    model = joblib.load(r'D:\AI-VTI\Machine Learning\Final_Project\model\xgb_real_estate_model.pkl')
    return model

try:
    pipeline = load_model()
except FileNotFoundError:
    st.error("Không tìm thấy file model (.pkl). Hãy kiểm tra lại đường dẫn!")
    st.stop()

# --- 3. GIAO DIỆN NHẬP LIỆU ---
st.title("🏠 Công cụ Định giá Bất động sản (XGBoost AI)")
st.markdown("Nhập thông tin căn nhà để nhận dự báo giá thị trường.")

with st.form("prediction_form"):
    st.header("Thông tin chi tiết")
    
    col1, col2 = st.columns(2)
    
    with col1:
        area = st.number_input("Diện tích (m²)", min_value=10.0, max_value=1000.0, value=50.0)
        kitchen_area = st.number_input("Diện tích bếp (m²)", min_value=0.0, max_value=100.0, value=10.0)
        rooms = st.number_input("Số phòng ngủ", min_value=-1, max_value=10, value=1)
        
    with col2:
        level = st.number_input("Tầng hiện tại", min_value=1, max_value=100, value=5)
        levels = st.number_input("Tổng số tầng tòa nhà", min_value=1, max_value=100, value=10)
        
        if level > levels:
            st.warning("⚠️ Lưu ý: Tầng hiện tại đang cao hơn tổng số tầng!")

    st.divider()

    # --- LOAD DATA TỌA ĐỘ ---
    df_geo = pd.read_csv(r'D:\AI-VTI\Machine Learning\Final_Project\data\region_toa_do.csv')

    if 'region' in df_geo.columns:
        df_geo['region'] = df_geo['region'].astype(str)
        region_geo_dict = df_geo.set_index('region').to_dict('index')
    else:
        st.error("File CSV không có cột 'region'.")
        st.stop()
    
    col3, col4, col5 = st.columns(3)
    
    with col3:
        # Danh sách vùng (ID: Name)
        region_code_map = {                  
            '2661': 'Saint Petersburg', '3446': 'Tỉnh Leningrad', '3': 'Moscow', '81': 'Ngoại ô Moscow',
            '2843': 'Vùng Krasnodar', '2871': 'Tỉnh Nizhny Novgorod', '3230': 'Tỉnh Rostov',
            '3106': 'Tỉnh Samara', '2922': 'Cộng hòa Tatarstan', '2900': 'Vùng Stavropol',
            '2722': 'Cộng hòa Bashkortostan', '6171': 'Tỉnh Sverdlovsk', '4417': 'Cộng hòa Komi', 
            '5282': 'Tỉnh Chelyabinsk', '5368': 'Tỉnh Irkutsk', '5520': 'Vùng Perm', 
            '6817': 'Vùng Altai', '9579': 'Cộng hòa Buryatia', '2604': 'Tỉnh Yaroslavl',
            '1010': 'Cộng hòa Udmurt', '7793': 'Tỉnh Pskov', '13919': 'Cộng hòa Bắc Ossetia — Alania',
            '2860': 'Tỉnh Kemerovo', '3019': 'Cộng hòa Chuvash', '4982': 'Cộng hòa Mari El',
            '9648': 'Cộng hòa Kabardino-Balkar', '5241': 'Cộng hòa Mordovia', '3870': 'Vùng Krasnoyarsk',
            '3991': 'Tỉnh Tyumen', '2359': 'Cộng hòa Khakassia', '9654': 'Tỉnh Novosibirsk',
            '2072': 'Tỉnh Voronezh', '8090': 'Cộng hòa Karelia', '4007': 'Cộng hòa Dagestan',
            '11171': 'Cộng hòa Sakha (Yakutia)', '10160': 'Vùng Zabaykalsky', '7873, 6937': 'Cộng hòa Crimea',
            '2594': 'Tỉnh Kirov', '8509': 'Cộng hòa Kalmykia', '11416': 'Cộng hòa Adygea',
            '11991': 'Cộng hòa Karachay-Cherkess', '5178': 'Cộng hòa Tyva', '13913': 'Cộng hòa Ingushetia',
            '6309': 'Cộng hòa Altai', '5952': 'Tỉnh Belgorod', '6543': 'Tỉnh Arkhangelsk',
            '2880': 'Tỉnh Tver', '5993': 'Tỉnh Penza', '2484': 'Khu tự trị Khanty-Mansi',
            '4240': 'Tỉnh Lipetsk', '5789': 'Tỉnh Vladimir', '14880': 'Khu tự trị Yamalo-Nenets',
            '1491': 'Tỉnh Ryazan', '2885': 'Cộng hòa Chechnya', '5794': 'Tỉnh Smolensk',
            '2528': 'Tỉnh Saratov', '4374': 'Tỉnh Vologda', '4695': 'Tỉnh Volgograd',
            '2328': 'Tỉnh Kaluga', '5143': 'Tỉnh Tula', '2806': 'Tỉnh Tambov',
            '14368': 'Tỉnh Murmansk', '5736': 'Tỉnh Novgorod', '7121': 'Tỉnh Kursk',
            '4086': 'Vùng Khabarovsk', '821': 'Tỉnh Bryansk', '10582': 'Tỉnh Astrakhan',
            '7896': 'Tỉnh Kaliningrad', '8640': 'Tỉnh Omsk', '5703': 'Tỉnh Kurgan',
            '10201': 'Tỉnh Tomsk', '4249': 'Tỉnh Ulyanovsk', '3153': 'Tỉnh Orenburg',
            '4189': 'Tỉnh Kostroma', '2814': 'Tỉnh Oryol', '13098': 'Vùng Kamchatka',
            '8894': 'Tỉnh Ivanovo', '7929': 'Tỉnh Amur', '16705': 'Tỉnh Magadan',
            '69': 'Tỉnh tự trị Do Thái (JAO)', '4963': 'Vùng Primorsky', '1901': 'Tỉnh Sakhalin',
            '61888': 'Khu tự trị Nenets'
        }

        region_options = list(region_code_map.values())
        selected_region_name = st.selectbox("Khu vực / Tỉnh", region_options)

        # --- TÌM ID TỪ TÊN ---
        name_to_code_map = {v: k for k, v in region_code_map.items()}
        # selected_code là '3', '77', v.v. (đây là giá trị cần đưa vào model)
        selected_code = name_to_code_map.get(selected_region_name)

    # --- TRA CỨU TỌA ĐỘ ---
    default_geo = region_geo_dict.get('3', {}) 
    current_geo = region_geo_dict.get(selected_code, default_geo)

    with col4:
        st.write("Vĩ độ (Latitude)")
        geo_lat = st.number_input(
            "Nhập Vĩ độ",
            min_value=float(current_geo.get('lat_min', -90)),
            max_value=float(current_geo.get('lat_max', 90)),
            value=float(current_geo.get('lat_center', 0)),
            format="%.6f",
            key="lat_input"
        )

    with col5:
        st.write("Kinh độ (Longitude)")
        geo_lon = st.number_input(
            "Nhập Kinh độ",
            min_value=float(current_geo.get('lon_min', -180)),
            max_value=float(current_geo.get('lon_max', 180)),
            value=float(current_geo.get('lon_center', 0)),
            format="%.6f",
            key="lon_input"
        )

    col6, col7 = st.columns(2)
    with col6:
        # --- SỬA LOGIC LOẠI TÒA NHÀ ---
        # Từ điển map Tên -> Giá trị số (để đưa vào model)
        building_type_dict = {
            "Khác": 0, "Nhà lắp ghép (Panel)": 1, 
            "Nguyên khối (Monolithic)": 2, "Gạch": 3, 
            "Nhà khối (Blocky)": 4, "Gỗ": 5
        }
        # Người dùng chọn tên
        selected_bt_name = st.selectbox("Loại tòa nhà", list(building_type_dict.keys()))
        # Code lấy giá trị số tương ứng (ví dụ chọn 'Gạch' -> lấy 3)
        building_type_val = building_type_dict[selected_bt_name]
        
    with col7:
        # --- SỬA LOGIC LOẠI BĐS ---
        object_type_dict = {"Thị trường thứ cấp": 1, "Tòa nhà mới": 11}
        selected_ot_name = st.selectbox("Loại BĐS", list(object_type_dict.keys()))
        object_type_val = object_type_dict[selected_ot_name]

    valuation_date = st.date_input("Ngày định giá", datetime.now())
    submit_btn = st.form_submit_button("💰 ĐỊNH GIÁ NGAY", type="primary")

# --- 4. XỬ LÝ DỰ ĐOÁN ---
if submit_btn:
    if area <= 0:
        st.error("❌ Lỗi: Diện tích nhà phải lớn hơn 0.")
    elif kitchen_area >= area:
        st.error(f"❌ Lỗi: Diện tích bếp ({kitchen_area}m²) >= Diện tích nhà ({area}m²)!")
    elif kitchen_area < 0:
        st.error("❌ Lỗi: Diện tích bếp không thể âm.")
    else:
        try:
            # --- TẠO DATAFRAME INPUT ---
            input_data = pd.DataFrame([{
                'geo_lat': geo_lat,
                'geo_lon': geo_lon,
                # Dùng selected_code đã tìm được ở trên
                'region': str(selected_code), 
                # Dùng giá trị số đã tra từ dict (Model trained on Int)
                'building_type': building_type_val,
                'level': level,
                'levels': levels,
                'rooms': rooms,
                'area': area,
                'kitchen_area': kitchen_area,
                # Dùng giá trị số
                'object_type': object_type_val,
                'year': valuation_date.year,
                'month': valuation_date.month
            }])

            # Dự đoán
            predicted_log_price = pipeline.predict(input_data)[0]
            predicted_price = np.exp(predicted_log_price)
            
            st.success("✅ Dự đoán thành công!")
            st.metric(
                label="Giá trị ước tính", 
                value=f"{predicted_price:,.0f} RUB",
                delta="Dựa trên mô hình XGBoost"
            )
        
        except Exception as e:
            st.error(f"Có lỗi xảy ra: {e}")