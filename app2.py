import io
import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="VLU Shopping Analytics",
    page_icon="🛍️",
    layout="wide"
)

# Visual theme: presentation only; data-processing logic remains unchanged.
px.defaults.template = "plotly_white"
px.defaults.color_discrete_sequence = ["#3977D5", "#20A58A", "#F2A541", "#8064C8", "#E47768", "#4BA8C7"]

st.markdown("""
<style>
:root {--navy:#17324D;--blue:#3977D5;--teal:#20A58A;}
.stApp {background:linear-gradient(180deg,#F7F9FC 0%,#F1F5FA 100%);color:#24364B;}
[data-testid="stHeader"] {background:rgba(247,249,252,.9);}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#17324D 0%,#234B68 100%);}
[data-testid="stSidebar"] * {color:#F4F8FC !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
 background:rgba(255,255,255,.075);border:1px solid rgba(255,255,255,.1);
 border-radius:10px;padding:8px 11px;margin:3px 0;transition:all .18s ease;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:rgba(255,255,255,.17);}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
 background:#3977D5;border-color:#76A7F0;box-shadow:0 3px 12px rgba(0,0,0,.13);
}
[data-testid="stSidebar"] hr {border-color:rgba(255,255,255,.18);}
h1,h2,h3 {color:#17324D !important;letter-spacing:-.35px;}
h1 {font-weight:800 !important;} h2,h3 {font-weight:720 !important;}
[data-testid="stMetric"] {
 background:#fff;border:1px solid #E2EAF3;border-radius:15px;padding:16px 18px;
 box-shadow:0 5px 18px rgba(31,57,84,.055);
}
[data-testid="stMetricLabel"] {color:#64758A !important;font-weight:650;}
[data-testid="stMetricValue"] {color:#1C4772 !important;font-weight:800;}
[data-testid="stVerticalBlockBorderWrapper"] {
 border-radius:14px;border-color:#E1E9F2;box-shadow:0 4px 15px rgba(31,57,84,.045);background:#fff;
}
[data-testid="stDataFrame"],[data-testid="stTable"] {border:1px solid #E1E9F2;border-radius:12px;overflow:hidden;}
.stButton>button,.stDownloadButton>button {
 border-radius:10px;border:0;background:linear-gradient(90deg,#3977D5,#2C91B7);
 color:#fff;font-weight:700;padding:.55rem 1.05rem;box-shadow:0 4px 12px rgba(57,119,213,.18);
}
.stButton>button:hover,.stDownloadButton>button:hover {color:#fff;border:0;transform:translateY(-1px);}
[data-testid="stFileUploader"] {background:#fff;border:1px dashed #AFC4D9;border-radius:14px;padding:10px;}
[data-testid="stAlert"] {border-radius:12px;}
[data-testid="stPlotlyChart"] {background:#fff;border:1px solid #E6EDF4;border-radius:14px;padding:8px;box-shadow:0 4px 15px rgba(31,57,84,.035);}
.block-container {padding-top:2rem;padding-bottom:3rem;max-width:1500px;}
div[data-testid="stMarkdownContainer"] p {line-height:1.58;}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div style="background:linear-gradient(110deg,#17324D 0%,#245B7A 58%,#238F91 100%);
padding:22px 28px;border-radius:18px;margin:2px 0 22px 0;
box-shadow:0 8px 22px rgba(23,50,77,.14);">
<div style="font-size:12px;letter-spacing:1.5px;color:#B9D9E8;font-weight:700;">
VAN LANG UNIVERSITY · DATA ANALYTICS</div>
<div style="font-size:29px;line-height:1.25;font-weight:850;color:#FFFFFF;margin-top:6px;">
VLU Shopping Behavior Analytics</div>
<div style="font-size:14px;color:#E0EDF4;margin-top:7px;">
Phân tích hành vi mua sắm trực tuyến của sinh viên Đại học Văn Lang</div>
</div>
""", unsafe_allow_html=True)

# =========================================================
# CẤU HÌNH
# =========================================================

# Bổ sung danh mục khoa chính thức của trường vào đây nếu muốn
# hiển thị cả những khoa chưa có người tham gia khảo sát.
FACULTY_MASTER = []

PAGE_NAMES = [
    "Tổng quan",
    "Kiểm tra dữ liệu",
    "Xử lý dữ liệu",
    "Phân tích hành vi",
    "Phân tích yếu tố ảnh hưởng",
    "Phân nhóm hành vi",
    "Dashboard",
    "Đề xuất kinh doanh",
]

# =========================================================
# HÀM ĐỌC VÀ XỬ LÝ DỮ LIỆU
# =========================================================

def read_file(uploaded_file):
    content = uploaded_file.getvalue()
    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        for encoding in ["utf-8-sig", "utf-8", "cp1258"]:
            try:
                return pd.read_csv(io.BytesIO(content), encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("Không đọc được CSV. Hãy lưu file ở định dạng CSV UTF-8.")

    if filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(content))

    raise ValueError("Chỉ hỗ trợ CSV, XLSX hoặc XLS.")


def clean_column_names(data):
    result = data.copy()
    result.columns = [
        re.sub(r"\s+", " ", str(col)).strip() or f"column_{i+1}"
        for i, col in enumerate(result.columns)
    ]
    return result


def norm(value):
    if pd.isna(value):
        return ""
    return str(value).strip().casefold()


def find_col(columns, keywords):
    for col in columns:
        name = str(col).casefold()
        if any(word.casefold() in name for word in keywords):
            return col
    return None


def split_multi_value(value):
    if pd.isna(value):
        return []
    return [
        x.strip()
        for x in re.split(r"[;,]", str(value))
        if x.strip()
    ]


def is_valid_attention_check(value):
    answers = {x.casefold() for x in split_multi_value(value)}
    return answers == {"hihi", "hehe"}


def extract_age(value):
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    # Tuổi chỉ chấp nhận một nhóm số; không lấy số từ khoảng tuổi hoặc năm sinh.
    if re.fullmatch(r"\d{1,3}\s*(tuổi|years old)?", text, flags=re.I):
        number = re.search(r"\d{1,3}", text)
        age = int(number.group())
        return age if 15 <= age <= 100 else pd.NA
    return pd.NA


def make_clean_data(source):
    data = source.copy()
    logs = []

    def log(rule, count, note=""):
        logs.append({
            "Quy tắc xử lý": rule,
            "Số bản ghi": int(count),
            "Ghi chú": note
        })

    original_count = len(data)

    # Loại phản hồi chưa từng mua sắm trực tuyến
    purchase_col = find_col(data.columns, ["đã từng mua sắm thông qua"])
    if purchase_col:
        mask = data[purchase_col].map(norm).eq("chưa từng")
        count = int(mask.sum())
        data = data.loc[~mask].copy()
        log("Loại người chưa từng mua sắm trực tuyến", count)
    else:
        log("Kiểm tra câu hỏi đã từng mua sắm", 0, "Không tìm thấy cột; cần kiểm tra tên câu hỏi.")

    # Chỉ giữ đúng hai lựa chọn Hihi và Hehe
    check_col = find_col(data.columns, ["câu hỏi kiểm tra"])
    if check_col:
        valid = data[check_col].apply(is_valid_attention_check)
        count = int((~valid).sum())
        data = data.loc[valid].copy()
        log("Loại phản hồi không đạt câu hỏi kiểm tra", count)
    else:
        log("Kiểm tra câu hỏi Hihi / Hehe", 0, "Không tìm thấy cột; cần kiểm tra tên câu hỏi.")

    # Chuẩn hóa tuổi
    age_col = find_col(data.columns, ["độ tuổi của bạn", "tuổi", "age"])
    if age_col:
        before = data[age_col].copy()
        converted = before.apply(extract_age)
        changed = int((before.notna() & (before.astype(str) != converted.astype(str))).sum())
        data[age_col] = pd.array(converted, dtype="Int64")
        log("Chuẩn hóa trường tuổi", changed, "Giá trị không thể xác định rõ được để trống.")
    else:
        log("Chuẩn hóa trường tuổi", 0, "Không tìm thấy cột tuổi.")

    # Loại dòng hoàn toàn trống
    before_count = len(data)
    data = data.dropna(how="all")
    log("Loại dòng hoàn toàn trống", before_count - len(data))

    # Loại dòng trùng hoàn toàn
    before_count = len(data)
    data = data.drop_duplicates(keep="first")
    log("Loại dòng trùng hoàn toàn", before_count - len(data))

    # Không đưa timestamp và câu hỏi kiểm tra vào tập phân tích
    remove_cols = [
        c for c in data.columns
        if c.strip().casefold() == "dấu thời gian"
        or "câu hỏi kiểm tra" in c.casefold()
    ]
    data = data.drop(columns=remove_cols, errors="ignore")

    # STT mới sau khi lọc, không dùng làm mã định danh gốc
    data = data.reset_index(drop=True)
    data.insert(0, "STT", np.arange(1, len(data) + 1))

    return data, pd.DataFrame(logs), original_count


def count_table(series, label="Câu trả lời", include_missing=True):
    s = series.copy()
    if include_missing:
        s = s.fillna("(Trống)")
    else:
        s = s.dropna()
    s = s.astype(str).str.strip()
    counts = s.value_counts().rename_axis(label).reset_index(name="Số người")
    counts["Tỷ lệ (%)"] = (counts["Số người"] / max(len(series), 1) * 100).round(1)
    return counts


def multi_count(series, label):
    values = []
    for value in series.dropna():
        values.extend(split_multi_value(value))
    if not values:
        return pd.DataFrame(columns=[label, "Lượt chọn", "Tỷ lệ người trả lời (%)"])
    counts = pd.Series(values).value_counts().rename_axis(label).reset_index(name="Lượt chọn")
    denominator = max(series.notna().sum(), 1)
    counts["Tỷ lệ người trả lời (%)"] = (counts["Lượt chọn"] / denominator * 100).round(1)
    return counts


def render_distribution(data, column, title, multi=False, chart_type="bar"):
    if column is None or column not in data.columns:
        return

    st.markdown(f"**{title}**")
    if multi:
        table = multi_count(data[column], "Lựa chọn")
        if table.empty:
            st.info("Chưa có câu trả lời cho câu hỏi này.")
            return
        fig = px.bar(
            table.sort_values("Lượt chọn", ascending=True),
            x="Lượt chọn", y="Lựa chọn", orientation="h",
            text="Lượt chọn", title=title
        )
        fig.update_layout(height=max(330, 42 * len(table)), margin=dict(l=10, r=15, t=55, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(table, use_container_width=True, hide_index=True)
        top = table.iloc[0]
        st.info(
            f"Nhận xét: “{top['Lựa chọn']}” là lựa chọn phổ biến nhất "
            f"với {int(top['Lượt chọn'])} lượt chọn "
            f"({top['Tỷ lệ người trả lời (%)']}% số người có trả lời câu hỏi)."
        )
    else:
        table = count_table(data[column])
        if table.empty:
            st.info("Chưa có câu trả lời cho câu hỏi này.")
            return
        fig = px.bar(
            table.sort_values("Số người", ascending=True),
            x="Số người", y="Câu trả lời", orientation="h",
            text="Số người", title=title
        )
        fig.update_layout(height=max(330, 42 * len(table)), margin=dict(l=10, r=15, t=55, b=20))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(table, use_container_width=True, hide_index=True)
        valid = table[table["Câu trả lời"] != "(Trống)"]
        if not valid.empty:
            top = valid.sort_values("Số người", ascending=False).iloc[0]
            denominator = int(data[column].notna().sum())
            pct = (top["Số người"] / denominator * 100) if denominator else 0
            st.info(
                f"Nhận xét: Nhóm “{top['Câu trả lời']}” chiếm tỷ lệ cao nhất "
                f"({int(top['Số người'])}/{denominator} câu trả lời hợp lệ, {pct:.1f}%)."
            )


def get_columns(data):
    cols = list(data.columns)
    mapping = {
        "year": find_col(cols, ["bạn đang học năm mấy"]),
        "faculty": find_col(cols, ["bạn thuộc khoa nào"]),
        "age": find_col(cols, ["độ tuổi của bạn", "tuổi"]),
        "gender": find_col(cols, ["giới tính của bạn"]),
        "frequency": find_col(cols, ["trong 30 ngày gần đây, bạn mua hàng trực tuyến bao nhiêu lần"]),
        "avg_spend": find_col(cols, ["trung bình mỗi lần mua hàng trực tuyến, bạn chi"]),
        "monthly_spend": find_col(cols, ["tổng số tiền bạn chi cho mua sắm trực tuyến"]),
        "items": find_col(cols, ["trung bình mỗi lần mua hàng, bạn thường mua bao nhiêu sản phẩm"]),
        "platform": find_col(cols, ["thường mua hàng trực tuyến trên nền tảng nào"]),
        "category": find_col(cols, ["thường mua nhóm sản phẩm nào"]),
        "shopping_time": find_col(cols, ["thường mua hàng trực tuyến vào thời điểm nào"]),
        "repurchase": find_col(cols, ["có thường mua lại sản phẩm"]),
        "repurchase_reason": find_col(cols, ["những điều khiến bạn quyết định mua lại"]),
        "review": find_col(cols, ["xem đánh giá của khách hàng khác"]),
        "compare": find_col(cols, ["có thường so sánh sản phẩm"]),
    }
    factor_cols = [
        c for c in cols
        if "mức độ ảnh hưởng của" in c.casefold()
        and "quyết định mua hàng trực tuyến" in c.casefold()
    ]
    return mapping, factor_cols


# =========================================================
# GIAO DIỆN VÀ NẠP FILE
# =========================================================

with st.sidebar:
    st.header("Chức năng")

    # Điều hướng được chia thành 3 phần để dễ theo dõi.
    # Chỉ một trang được chọn tại một thời điểm.
    def select_page(widget_key):
        st.session_state["selected_page"] = st.session_state[widget_key]
        for other_key in ["nav_data", "nav_analysis", "nav_summary"]:
            if other_key != widget_key:
                st.session_state[other_key] = None

    if "selected_page" not in st.session_state:
        st.session_state["selected_page"] = "Tổng quan"
    if "nav_data" not in st.session_state:
        st.session_state["nav_data"] = "Tổng quan"
    if "nav_analysis" not in st.session_state:
        st.session_state["nav_analysis"] = None
    if "nav_summary" not in st.session_state:
        st.session_state["nav_summary"] = None

    st.markdown("### **Quản lý dữ liệu**")
    st.radio(
        "Quản lý dữ liệu",
        ["Tổng quan", "Kiểm tra dữ liệu", "Xử lý dữ liệu"],
        key="nav_data",
        label_visibility="collapsed",
        on_change=select_page,
        args=("nav_data",)
    )

    st.markdown("---")
    st.radio(
        "Phân tích dữ liệu",
        ["Phân tích hành vi", "Phân tích yếu tố ảnh hưởng", "Phân nhóm hành vi"],
        key="nav_analysis",
        label_visibility="collapsed",
        on_change=select_page,
        args=("nav_analysis",)
    )

    st.markdown("---")
    st.radio(
        "Tổng hợp và ứng dụng",
        ["Dashboard", "Đề xuất kinh doanh"],
        key="nav_summary",
        label_visibility="collapsed",
        on_change=select_page,
        args=("nav_summary",)
    )

    page = st.session_state["selected_page"]

uploaded = st.file_uploader(
    "Tải file khảo sát Google Forms",
    type=["csv", "xlsx", "xls"]
)

if uploaded is None:
    st.info("Vui lòng tải file khảo sát CSV hoặc Excel để bắt đầu.")
    st.stop()

try:
    raw = clean_column_names(read_file(uploaded))
except Exception as error:
    st.error(f"Không thể đọc file: {error}")
    st.stop()

if raw.empty:
    st.warning("File chưa có phản hồi.")
    st.stop()

raw = raw.replace(r"^\s*$", np.nan, regex=True)
cleaned, cleaning_log, original_count = make_clean_data(raw)
# Tập phân tích bỏ cột STT khỏi tính toán nếu cần; STT vẫn dùng để hiển thị.
analysis_data = cleaned.copy()
mapping, factor_cols = get_columns(analysis_data)

# =========================================================
# TỔNG QUAN
# =========================================================


if page == "Tổng quan":
    st.subheader("Tổng quan dữ liệu")

    # Thống kê dữ liệu khảo sát gốc
    missing_total = int(raw.isna().sum().sum())
    duplicate_total = int(raw.duplicated(keep="first").sum())

    # Các chỉ số tổng quan
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Số phản hồi", f"{len(raw):,}")
    c2.metric("Số cột", f"{len(raw.columns):,}")
    c3.metric("Ô trống", f"{missing_total:,}")
    c4.metric("Dòng trùng hoàn toàn", f"{duplicate_total:,}")

    # Xem trước dữ liệu khảo sát gốc
    st.markdown("### Xem trước dữ liệu")

    st.dataframe(
        raw.head(30),
        use_container_width=True,
        hide_index=True
    )

    # Thông tin cấu trúc dữ liệu
    info = pd.DataFrame({
        "Tên cột": raw.columns,
        "Kiểu dữ liệu": [
            str(raw[col].dtype) for col in raw.columns
        ],
        "Có dữ liệu": [
            int(raw[col].notna().sum()) for col in raw.columns
        ],
        "Thiếu": [
            int(raw[col].isna().sum()) for col in raw.columns
        ],
        "Số giá trị khác nhau": [
            int(raw[col].nunique(dropna=True))
            for col in raw.columns
        ]
    })

    st.markdown("### Cấu trúc dữ liệu")

    st.dataframe(
        info,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# KIỂM TRA DỮ LIỆU
# =========================================================

elif page == "Kiểm tra dữ liệu":
    st.subheader("Kiểm tra chất lượng dữ liệu")
    missing_total = int(raw.isna().sum().sum())
    duplicate_total = int(raw.duplicated(keep="first").sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Tổng số phản hồi", f"{len(raw):,}")
    c2.metric("Tổng ô dữ liệu thiếu", f"{missing_total:,}")
    c3.metric("Dòng trùng hoàn toàn", f"{duplicate_total:,}")

    st.divider()
    st.markdown("### 1. Giá trị thiếu theo cột")
    missing = raw.isna().sum().rename_axis("Tên câu hỏi").reset_index(name="Số ô thiếu")
    missing = missing[missing["Số ô thiếu"] > 0].sort_values("Số ô thiếu", ascending=False)
    if missing.empty:
        st.success("Không phát hiện dữ liệu thiếu.")
    else:
        st.dataframe(
            missing, use_container_width=True, hide_index=True, height=400,
            column_config={
                "Tên câu hỏi": st.column_config.TextColumn("Tên câu hỏi", width="large"),
                "Số ô thiếu": st.column_config.NumberColumn("Số ô thiếu", width="small")
            }
        )

    st.divider()
    st.markdown("### 2. Kiểm tra bản ghi trùng lặp")
    duplicate_rows = raw[raw.duplicated(keep="first")]
    if duplicate_rows.empty:
        st.success("Không phát hiện dòng trùng hoàn toàn.")
    else:
        st.warning(f"Phát hiện {len(duplicate_rows)} dòng trùng hoàn toàn.")
        with st.expander("Xem các bản ghi trùng"):
            st.dataframe(duplicate_rows, use_container_width=True, height=300)

    st.divider()
    st.markdown("### 3. Kiểm tra câu trả lời của cột")
    selected = st.selectbox("Chọn câu hỏi", list(raw.columns))
    answers = raw[selected].fillna("(Trống)").astype(str).value_counts().rename_axis("Câu trả lời").reset_index(name="Số lần xuất hiện")
    st.dataframe(answers, use_container_width=True, hide_index=True, height=400)

# =========================================================
# LÀM SẠCH DỮ LIỆU
# =========================================================

elif page == "Xử lý dữ liệu":
    st.subheader("Xử lý dữ liệu")
    c1, c2, c3 = st.columns(3)
    c1.metric("Dữ liệu ban đầu", f"{len(raw):,}")
    c2.metric("Dữ liệu sau xử lý", f"{len(cleaned):,}")
    c3.metric("Bản ghi đã loại", f"{len(raw) - len(cleaned):,}")

    st.markdown("### Nhật ký xử lý")
    st.dataframe(cleaning_log, use_container_width=True, hide_index=True)

    st.markdown("### Dữ liệu sau xử lý")
    st.dataframe(cleaned, use_container_width=True, hide_index=True, height=480)

    st.download_button(
        "Tải dữ đã xử lý",
        data=cleaned.to_csv(index=False).encode("utf-8-sig"),
        file_name="clean_data.csv",
        mime="text/csv"
    )

# =========================================================
# PHÂN TÍCH HÀNH VI
# =========================================================

elif page == "Phân tích hành vi":
    st.subheader("Phân tích hành vi mua sắm")
    st.markdown("### Cấu hình chiều phân tích")

    slice_options = {
        "Tổng hợp toàn mẫu": None,
        "Theo Nền tảng TMĐT (Kênh bán)": ("platform", True),
        "Theo Tổng chi tiêu 30 ngày (Giá trị khách hàng)": ("monthly_spend", False),
        "Theo Tần suất mua 30 ngày (Mức độ tích cực)": ("frequency", False),
        "Theo Năm học (Vòng đời sinh viên)": ("year", False),
        "Theo Giới tính (Nhân khẩu học)": ("gender", False),
    }

    selected_mode = st.radio(
        "Chế độ phân tích",
        list(slice_options.keys()),
        horizontal=True
    )

    selected_data = analysis_data.copy()
    slice_config = slice_options[selected_mode]
    active_key = None

    if slice_config is not None:
        active_key, is_multi = slice_config
        target_col = mapping.get(active_key)

        if not target_col or target_col not in analysis_data.columns:
            st.error("Không tìm thấy cột dữ liệu tương ứng trong file khảo sát.")
            st.stop()

        if is_multi:
            counts = multi_count(analysis_data[target_col], "Giá trị")
            valid_values = counts["Giá trị"].tolist()
            count_map = dict(zip(counts["Giá trị"], counts["Lượt chọn"]))
        else:
            counts = count_table(analysis_data[target_col], "Giá trị", include_missing=False)
            valid_values = counts["Giá trị"].tolist()
            count_map = dict(zip(counts["Giá trị"], counts["Số người"]))

        if not valid_values:
            st.warning("Chưa có dữ liệu hợp lệ cho tiêu chí này.")
            st.stop()

        selected_val = st.selectbox(
            "Chọn nhóm đối tượng cần phân tích sâu",
            valid_values,
            format_func=lambda x: f"{x} ({int(count_map.get(x, 0))} phản hồi)"
        )

        if is_multi:
            mask = analysis_data[target_col].apply(
                lambda v: selected_val in split_multi_value(v)
            )
        else:
            mask = analysis_data[target_col].astype(str).str.strip() == selected_val

        selected_data = analysis_data.loc[mask].copy()
        st.info(f"Đang hiển thị hành vi của **{len(selected_data)}** sinh viên thuộc nhóm **{selected_val}**.")

    def section(title):
        st.markdown("---")
        st.markdown(f"## {title}")

    section("01. THÔNG TIN NGƯỜI THAM GIA")
    if active_key != "year":
        render_distribution(selected_data, mapping["year"], "Năm học")
    render_distribution(selected_data, mapping["age"], "Độ tuổi")
    if active_key != "gender":
        render_distribution(selected_data, mapping["gender"], "Giới tính")

    section("02. HÀNH VI CHI TIÊU VÀ TẦN SUẤT")
    if active_key != "frequency":render_distribution(selected_data, mapping["frequency"], "Số lần mua trong 30 ngày")
    render_distribution(selected_data, mapping["avg_spend"], "Chi tiêu trung bình mỗi lần mua")
    if active_key != "monthly_spend":
        render_distribution(selected_data, mapping["monthly_spend"], "Tổng chi tiêu trong 30 ngày")
    render_distribution(selected_data, mapping["items"], "Số sản phẩm mỗi lần mua")

    section("03. KÊNH MUA SẮM VÀ DANH MỤC SẢN PHẨM")
    render_distribution(selected_data, mapping["platform"], "Nền tảng thương mại điện tử", multi=True)
    render_distribution(selected_data, mapping["category"], "Nhóm sản phẩm thường mua", multi=True)

    section("04. THÓI QUEN RA QUYẾT ĐỊNH VÀ MUA LẠI")
    render_distribution(selected_data, mapping["shopping_time"], "Thời điểm mua sắm", multi=True)
    render_distribution(selected_data, mapping["review"], "Mức độ xem đánh giá")
    render_distribution(selected_data, mapping["compare"], "Mức độ so sánh sản phẩm")
    render_distribution(selected_data, mapping["repurchase"], "Tần suất mua lại")
    render_distribution(selected_data, mapping["repurchase_reason"], "Lý do mua lại", multi=True)

# =========================================================
# PHÂN TÍCH YẾU TỐ ẢNH HƯỞNG
# =========================================================

elif page == "Phân tích yếu tố ảnh hưởng":
    st.subheader("Phân tích các yếu tố ảnh hưởng đến quyết định mua")
    if not factor_cols:
        st.warning("Không tìm thấy các cột thang đo yếu tố ảnh hưởng.")
        st.stop()

    factor_rows = []
    for col in factor_cols:
        values = pd.to_numeric(analysis_data[col], errors="coerce")
        valid = values.dropna()
        if len(valid) == 0:
            continue
        factor_rows.append({
            "Yếu tố": re.sub(r"^Câu\s*\d+\.\s*", "", str(col)).split(" đến quyết định")[0],
            "Điểm trung bình": round(valid.mean(), 2),
            "Đánh giá 4–5 (%)": round((valid.ge(4).mean()) * 100, 1),
            "Số phản hồi": len(valid),
            "_column": col
        })

    factors = pd.DataFrame(factor_rows)
    if factors.empty:
        st.warning("Chưa có dữ liệu hợp lệ để phân tích.")
        st.stop()

    factors = factors.sort_values("Điểm trung bình", ascending=False)
    st.markdown("### Xếp hạng các yếu tố")
    fig = px.bar(
        factors.sort_values("Điểm trung bình"),
        x="Điểm trung bình", y="Yếu tố", orientation="h",
        text="Điểm trung bình", range_x=[0, 5],
        title="Điểm trung bình theo thang đo 1–5"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        factors.drop(columns=["_column"]),
        use_container_width=True,
        hide_index=True
    )

    top = factors.iloc[0]
    st.info(
        f"Nhận xét: {top['Yếu tố']} có điểm trung bình cao nhất "
        f"({top['Điểm trung bình']}/5); {top['Đánh giá 4–5 (%)']}% "
        f"người trả lời đánh giá yếu tố này ở mức 4 hoặc 5."
    )

    st.markdown("### Phân bố mức đánh giá từng yếu tố")
    factor_long = []
    for col in factor_cols:
        values = pd.to_numeric(analysis_data[col], errors="coerce").dropna()
        factor_name = re.sub(r"^Câu\s*\d+\.\s*", "", str(col)).split(" đến quyết định")[0]
        for score, count in values.value_counts().items():
            factor_long.append({"Yếu tố": factor_name, "Mức đánh giá": str(int(score)), "Số phản hồi": int(count)})
    if factor_long:
        long_df = pd.DataFrame(factor_long)
        fig2 = px.bar(
            long_df, x="Yếu tố", y="Số phản hồi", color="Mức đánh giá",
            barmode="stack", title="Phân bố mức đánh giá (1–5)"
        )
        st.plotly_chart(fig2, use_container_width=True)


# =========================================================
# PHÂN NHÓM HÀNH VI BẰNG K-MEANS
# =========================================================

elif page == "Phân nhóm hành vi":
    from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

    st.subheader("Phân nhóm hành vi mua sắm (Customer Segmentation - K-Means)")
    st.write(
        "Phân cụm K-Means giúp chia tập sinh viên khảo sát thành các nhóm có đặc điểm hành vi "
        "và mức độ chi tiêu tương đồng để doanh nghiệp thiết kế chiến lược tiếp cận phù hợp."
    )

    # 1. Danh mục biến hành vi đơn lựa chọn (Categorical)
    single_cat_keys = {
        "frequency": "Số lần mua trong 30 ngày",
        "avg_spend": "Chi tiêu trung bình mỗi lần mua",
        "monthly_spend": "Tổng chi tiêu trong 30 ngày",
        "items": "Số sản phẩm mỗi lần mua",
        "repurchase": "Tần suất mua lại",
        "review": "Mức độ xem đánh giá",
        "compare": "Mức độ so sánh sản phẩm",
        "year": "Năm học",
        "gender": "Giới tính",
    }

    # 2. Danh mục biến đa lựa chọn (Multi-select)
    multi_cat_keys = {
        "platform": "Nền tảng thương mại điện tử",
        "category": "Nhóm sản phẩm thường mua",
        "shopping_time": "Thời điểm mua sắm",
    }

    available_vars = {}
    for k, label in single_cat_keys.items():
        if mapping.get(k) and mapping[k] in analysis_data.columns:
            available_vars[label] = ("single", mapping[k])

    for k, label in multi_cat_keys.items():
        if mapping.get(k) and mapping[k] in analysis_data.columns:
            available_vars[label] = ("multi", mapping[k])

    if mapping.get("age") and mapping["age"] in analysis_data.columns:
        available_vars["Độ tuổi"] = ("num", mapping["age"])

    for col in factor_cols:
        short_name = re.sub(r"^Câu\s*\d+\.\s*", "", str(col)).split(" đến quyết định")[0]
        available_vars[f"Yếu tố: {short_name}"] = ("num", col)

    if len(available_vars) < 2:
        st.warning("Cần ít nhất 2 biến hành vi phù hợp trong dữ liệu để phân cụm.")
        st.stop()

    default_selected = [
        x for x in [
            "Số lần mua trong 30 ngày",
            "Tổng chi tiêu trong 30 ngày",
            "Tần suất mua lại",
            "Mức độ xem đánh giá",
            "Mức độ so sánh sản phẩm",
        ] if x in available_vars
    ]

    selected = st.multiselect(
        "Chọn các biến hành vi dùng để phân cụm",
        list(available_vars.keys()),
        default=default_selected if len(default_selected) >= 2 else list(available_vars.keys())[:3]
    )

    k = st.slider("Số cụm khách hàng (K)", min_value=2, max_value=6, value=3)

    if st.button("Chạy phân cụm hành vi", type="primary"):
        if len(selected) < 2:
            st.error("Vui lòng chọn ít nhất 2 biến để phân cụm.")
            st.stop()

        # Lọc các dòng có ít nhất 1 dữ liệu hợp lệ trong các cột đã chọn
        selected_cols = [available_vars[label][1] for label in selected]
        valid_mask = analysis_data[selected_cols].notna().any(axis=1)
        sub_df = analysis_data.loc[valid_mask].copy()

        if len(sub_df) <= k:
            st.error(f"Số phản hồi hợp lệ ({len(sub_df)}) phải lớn hơn số cụm K={k}.")
            st.stop()

        # Mã hóa từng loại biến đúng bản chất dữ liệu
        encoded_parts = []
        for label in selected:
            v_type, col = available_vars[label]
            if v_type == "single":
                s = sub_df[col].fillna("Không rõ").astype(str).str.strip()
                dummies = pd.get_dummies(s, prefix=label, dtype=float)
                encoded_parts.append(dummies)

            elif v_type == "multi":
                lists = sub_df[col].apply(split_multi_value)
                mlb = MultiLabelBinarizer()
                mat = mlb.fit_transform(lists)
                if mat.shape[1] > 0:
                    cols_mlb = [f"{label}: {cls}" for cls in mlb.classes_]
                    encoded_parts.append(pd.DataFrame(mat, columns=cols_mlb, index=sub_df.index, dtype=float))

            elif v_type == "num":
                nums = pd.to_numeric(sub_df[col], errors="coerce")
                nums = nums.fillna(nums.median())
                scaled = StandardScaler().fit_transform(nums.values.reshape(-1, 1))
                encoded_parts.append(pd.DataFrame(scaled, columns=[label], index=sub_df.index))

        if not encoded_parts:
            st.error("Không trích xuất được đặc trưng hợp lệ từ các biến đã chọn.")
            st.stop()

        X_encoded = pd.concat(encoded_parts, axis=1)

        # Biểu đồ gợi ý chọn K (Silhouette & Inertia cho K từ 2 đến min(6, n-1))
        max_k = min(6, len(sub_df) - 1)
        eval_rows = []
        for k_try in range(2, max_k + 1):
            km_try = KMeans(n_clusters=k_try, random_state=42, n_init=10)
            labels_try = km_try.fit_predict(X_encoded)
            sil = silhouette_score(X_encoded, labels_try) if len(set(labels_try)) > 1 else np.nan
            eval_rows.append({"Số cụm K": k_try, "Silhouette Score": round(sil, 3), "Inertia": round(km_try.inertia_, 1)})
        eval_df = pd.DataFrame(eval_rows)

        # Huấn luyện mô hình với K người dùng chọn
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_ids = model.fit_predict(X_encoded)

        if len(set(cluster_ids)) < 2:
            st.error("Mô hình chỉ gom vào 1 cụm duy nhất. Hãy chọn thêm biến hành vi khác.")
            st.stop()

        result = sub_df.copy()
        result["Cụm"] = [f"Cụm {i + 1}" for i in cluster_ids]
        sil_current = silhouette_score(X_encoded, cluster_ids)
        c1, c2, c3 = st.columns(3)
        c1.metric("Số phản hồi đã phân nhóm", f"{len(result):,}")
        c2.metric("Số cụm K", f"{k}")
        c3.metric("Hệ số Silhouette", f"{sil_current:.3f}")

        with st.expander("Xem bảng đánh giá gợi ý chọn số cụm K tối ưu (K = 2..6)"):
            st.dataframe(eval_df, use_container_width=True, hide_index=True)
            st.caption("Gợi ý: Chọn giá trị K có Silhouette Score cao hơn và đường Inertia bắt đầu giảm chậm lại (điểm khuỷu tay).")

        # Quy mô từng cụm
        st.markdown("### 1. Quy mô từng nhóm hành vi")
        counts = result["Cụm"].value_counts().rename_axis("Cụm").reset_index(name="Số phản hồi")
        counts["Tỷ lệ (%)"] = (counts["Số phản hồi"] / len(result) * 100).round(1)
        counts = counts.sort_values("Cụm")

        col_chart, col_tbl = st.columns([3, 2])
        col_chart.plotly_chart(
            px.bar(counts, x="Cụm", y="Số phản hồi", text="Tỷ lệ (%)", title="Phân bố sinh viên theo từng cụm"),
            use_container_width=True
        )
        col_tbl.dataframe(counts, use_container_width=True, hide_index=True)

        # Bảng chân dung đặc trưng phổ biến nhất của từng cụm (Cluster Persona)
        st.markdown("### 2. Chân dung đặc trưng từng cụm (Cluster Profile)")
        profile_rows = []
        for cluster_name, group in result.groupby("Cụm", sort=True):
            row = {
                "Cụm": cluster_name,
                "Quy mô": f"{len(group)} ({len(group)/len(result)*100:.1f}%)"
            }
            for label in selected:
                v_type, col = available_vars[label]
                if v_type == "single":
                    modes = group[col].dropna().astype(str).str.strip().mode()
                    row[label] = modes.iloc[0] if not modes.empty else "—"
                elif v_type == "multi":
                    mc = multi_count(group[col], "val")
                    row[label] = mc.iloc[0]["val"] if not mc.empty else "—"
                elif v_type == "num":
                    vals = pd.to_numeric(group[col], errors="coerce").dropna()
                    row[label] = f"TB: {vals.mean():.2f}" if len(vals) else "—"
            profile_rows.append(row)

        profile_df = pd.DataFrame(profile_rows)
        st.dataframe(profile_df, use_container_width=True, hide_index=True)

        # Dữ liệu chi tiết & tải xuống
        st.markdown("### 3. Danh sách gán nhãn cụm cho từng phản hồi")
        output = result[["STT"] + selected_cols + ["Cụm"]]
        st.dataframe(output, use_container_width=True, hide_index=True)
        st.download_button(
            "Tải kết quả phân cụm (.CSV)",
            data=output.to_csv(index=False).encode("utf-8-sig"),file_name="ket_qua_phan_nhom_hanh_vi.csv",mime="text/csv")



# =========================================================
# DASHBOARD
# =========================================================

elif page == "Dashboard":
    st.subheader("Dashboard tổng quan")
    n = len(analysis_data)
    freq_col = mapping["frequency"]
    platform_col = mapping["platform"]
    spend_col = mapping["avg_spend"]
    repurchase_col = mapping["repurchase"]

    def top_value(series, multi=False):
        if series is None:
            return "—"
        counts = multi_count(series, "Lựa chọn") if multi else count_table(series)
        if counts.empty:
            return "—"
        key = "Lượt chọn" if multi else "Số người"
        label = "Lựa chọn" if multi else "Câu trả lời"
        return str(counts.sort_values(key, ascending=False).iloc[0][label])

    # Tỷ lệ mua thường xuyên: gộp "Thường xuyên" và "Rất thường xuyên"
    repeat_rate = None
    if repurchase_col:
        s = analysis_data[repurchase_col].map(norm)
        denom = int(s.ne("").sum())
        if denom:
            repeat_rate = round(s.isin(["thường xuyên", "rất thường xuyên"]).sum() / denom * 100, 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Phản hồi hợp lệ", f"{n:,}")
    c2.metric("Tần suất mua phổ biến", top_value(analysis_data[freq_col]) if freq_col else "—")
    c3.metric("Nền tảng phổ biến", top_value(analysis_data[platform_col], True) if platform_col else "—")
    c4.metric("Mua lại thường xuyên", f"{repeat_rate}%" if repeat_rate is not None else "—")

    st.markdown("### Hành vi mua sắm")
    left, right = st.columns(2)
    if freq_col:
        freq_table = count_table(analysis_data[freq_col])
        left.plotly_chart(
            px.bar(freq_table, x="Câu trả lời", y="Số người", title="Tần suất mua trong 30 ngày"),
            use_container_width=True
        )
    if spend_col:
        spend_table = count_table(analysis_data[spend_col])
        right.plotly_chart(
            px.bar(spend_table, x="Câu trả lời", y="Số người", title="Chi tiêu trung bình mỗi lần mua"),
            use_container_width=True
        )

    st.markdown("### Nền tảng và sản phẩm")
    left, right = st.columns(2)
    if platform_col:
        ptable = multi_count(analysis_data[platform_col], "Nền tảng")
        left.plotly_chart(
            px.bar(ptable, x="Lượt chọn", y="Nền tảng", orientation="h", title="Nền tảng được sử dụng"),
            use_container_width=True
        )
    if mapping["category"]:
        ctable = multi_count(analysis_data[mapping["category"]], "Nhóm sản phẩm")
        right.plotly_chart(
            px.bar(ctable, x="Lượt chọn", y="Nhóm sản phẩm", orientation="h", title="Nhóm sản phẩm thường mua"),
            use_container_width=True
        )

    st.markdown("### Yếu tố ảnh hưởng nổi bật")
    if factor_cols:
        rows = []
        for col in factor_cols:
            vals = pd.to_numeric(analysis_data[col], errors="coerce").dropna()
            if len(vals):
                rows.append({
                    "Yếu tố": re.sub(r"^Câu\s*\d+\.\s*", "", str(col)).split(" đến quyết định")[0],
                    "Điểm trung bình": vals.mean()
                })
        if rows:
            ft = pd.DataFrame(rows).sort_values("Điểm trung bình", ascending=False)
            st.plotly_chart(
                px.bar(ft, x="Điểm trung bình", y="Yếu tố", orientation="h",
                       range_x=[0, 5], title="Điểm trung bình các yếu tố (thang 1–5)"),
                use_container_width=True
            )

    st.caption(f"Dữ liệu được cập nhật theo {n:,} phản hồi hợp lệ trong file hiện tại.")

# =========================================================
# ĐỀ XUẤT KINH DOANH
# =========================================================

elif page == "Đề xuất kinh doanh":
    st.subheader("Đề xuất kinh doanh từ kết quả khảo sát")
    st.caption("Các đề xuất được tạo từ những xu hướng quan sát được trong mẫu khảo sát hiện tại.")

    recommendations = []

    if mapping["platform"]:
        p = multi_count(analysis_data[mapping["platform"]], "Nền tảng")
        if not p.empty:
            top = p.iloc[0]
            recommendations.append((
                "Ưu tiên kênh bán hàng",
                f"{top['Nền tảng']} là nền tảng có lượt lựa chọn cao nhất ({int(top['Lượt chọn'])} lượt). "
                "Doanh nghiệp có thể ưu tiên tối ưu gian hàng, nội dung sản phẩm và quy trình chăm sóc trên kênh này, "
                "đồng thời thử nghiệm các kênh khác với ngân sách nhỏ."
            ))

    if mapping["category"]:
        p = multi_count(analysis_data[mapping["category"]], "Nhóm sản phẩm")
        if not p.empty:
            top = p.iloc[0]
            recommendations.append((
                "Ưu tiên danh mục sản phẩm",
                f"{top['Nhóm sản phẩm']} là nhóm được lựa chọn nhiều nhất ({int(top['Lượt chọn'])} lượt). "
                "Doanh nghiệp có thể ưu tiên nội dung, tồn kho và chương trình thử nghiệm cho nhóm này; "
                "không nên xem lượt chọn khảo sát là dự báo doanh số."
            ))

    if factor_cols:
        rows = []
        for col in factor_cols:
            vals = pd.to_numeric(analysis_data[col], errors="coerce").dropna()
            if len(vals):
                rows.append((col, vals.mean(), (vals.ge(4).mean() * 100)))
        if rows:
            best = sorted(rows, key=lambda x: x[1], reverse=True)[0]
            factor_name = re.sub(r"^Câu\s*\d+\.\s*", "", str(best[0])).split(" đến quyết định")[0]
            recommendations.append((
                "Tập trung yếu tố quyết định mua",
                f"{factor_name} có điểm trung bình cao nhất ({best[1]:.2f}/5), "
                f"với {best[2]:.1f}% đánh giá ở mức 4–5. "
                "Doanh nghiệp nên kiểm tra khả năng cải thiện yếu tố này trong nội dung và trải nghiệm mua hàng."
            ))

    if mapping["repurchase"]:
        rep = count_table(analysis_data[mapping["repurchase"]])
        if not rep.empty:
            valid = rep[rep["Câu trả lời"] != "(Trống)"]
            if not valid.empty:
                top = valid.sort_values("Số người", ascending=False).iloc[0]
                recommendations.append((
                    "Cải thiện mua lại và giữ chân",
                    f"Mức mua lại được chọn nhiều nhất là “{top['Câu trả lời']}” "
                    f"({int(top['Số người'])} người). Doanh nghiệp có thể thử nghiệm chương trình khách hàng thân thiết, "
                    "nhắc mua lại phù hợp và chăm sóc sau bán; cần đo lường hiệu quả trước khi mở rộng."
                ))

    if not recommendations:
        st.info("Chưa đủ dữ liệu để tạo đề xuất. Hãy kiểm tra các cột khảo sát.")
    else:
        for i, (title, description) in enumerate(recommendations, 1):
            with st.container(border=True):
                st.markdown(f"**{i}. {title}**")
                st.write(description)

    st.warning(
        "Đây là gợi ý định hướng dựa trên dữ liệu khảo sát tự khai báo, "
        "không phải bằng chứng về quan hệ nhân quả hoặc đại diện cho toàn bộ sinh viên."
    )
