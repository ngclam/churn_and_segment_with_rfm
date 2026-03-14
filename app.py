# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

st.set_page_config(page_title="Customer Churn + RFM", layout="wide")
st.title("📊 PHÂN TÍCH KHÁCH HÀNG – RFM + DỰ ĐOÁN CHURN")

# --- Cấu hình đường dẫn file local ---
LOCAL_FILE = Path("./dataset/365sharing_banhang.xlsx")

if not LOCAL_FILE.exists():
    st.error(f"Không tìm thấy file local: {LOCAL_FILE.resolve()}\nVui lòng kiểm tra đường dẫn './dataset/365sharing_banhang.xlsx'.")
    st.stop()

st.sidebar.markdown("**Đang dùng file local:**")
st.sidebar.write(str(LOCAL_FILE))

# Cho phép tải file gốc xuống
try:
    file_bytes = LOCAL_FILE.read_bytes()
    st.sidebar.download_button(
        label="📥 Tải file Excel gốc",
        data=file_bytes,
        file_name=LOCAL_FILE.name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
except Exception:
    pass

# --- Hàm load & tiền xử lý (cache) ---
@st.cache_data(ttl=3600)
def load_and_clean(path):
    xls = pd.ExcelFile(path)
    if "DoanhThu" not in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=xls.sheet_names[0])
    else:
        df = pd.read_excel(path, sheet_name="DoanhThu")
    master_df = df.copy()
    master_df['Ngày Xuất'] = pd.to_datetime(master_df.get('Ngày Xuất'), errors='coerce', dayfirst=True)
    master_df.dropna(subset=['Khách hàng', 'Tiền Xuất', 'Ngày Xuất'], inplace=True)
    master_df = master_df[
        ~master_df['Khách hàng'].astype(str).str.contains("(bán lẻ)|(khách lẻ)|(bán lẽ)|(khách lẽ)", case=False, na=False)
    ]
    master_df = master_df[~((master_df.get('SL Xuất') == 0) & (master_df.get('Tiền Xuất') > 0))]
    master_df = master_df[master_df['Tiền Xuất'] > 0]
    return xls.sheet_names, master_df

# --- Load dữ liệu ---
with st.spinner("Đang nạp và tiền xử lý dữ liệu từ file local..."):
    sheet_names, master_df = load_and_clean(str(LOCAL_FILE))

# --- Tính RFM và features cho model (cached in-memory after load) ---
@st.cache_data(ttl=3600)
def prepare_rfm_and_modeldata(master_df):
    snaps_date = master_df['Ngày Xuất'].max() + pd.Timedelta(days=1)
    customer_summary = (
        master_df.groupby("Khách hàng")
        .agg(
            Monetary=("Tiền Xuất", "sum"),
            Frequency=("Mã", "count"),
            Recency=("Ngày Xuất", lambda x: (snaps_date - x.max()).days)
        )
    )
    # qcut với duplicates='drop' an toàn hơn khi ít khách
    customer_summary["R_Score"] = pd.qcut(customer_summary["Recency"], 4, labels=[4,3,2,1], duplicates='drop')
    customer_summary["F_Score"] = pd.qcut(customer_summary["Frequency"], 4, labels=[1,2,3,4], duplicates='drop')
    customer_summary["M_Score"] = pd.qcut(customer_summary["Monetary"], 4, labels=[1,2,3,4], duplicates='drop')

    def customer_segment_4groups(row):
        try:
            if row['R_Score'] >= 4 and row['F_Score'] >= 3 and row['M_Score'] >= 3:
                return 'Khách hàng trung thành'
            elif row['R_Score'] >= 3 and row['F_Score'] <= 2 and row['M_Score'] <= 2:
                return 'Khách hàng Tiềm năng / Mới'
            elif row['R_Score'] <= 2 and row['F_Score'] >= 3 and row['M_Score'] >= 3:
                return 'Khách hàng có nguy cơ rời bỏ'
            else:
                return 'Khách hàng Thường / Đã mất'
        except Exception:
            return 'Khách hàng Thường / Đã mất'

    customer_summary["Customer_Segmentation"] = customer_summary.apply(customer_segment_4groups, axis=1)

    # Chuẩn bị data cho model churn
    max_date = master_df["Ngày Xuất"].max()
    cutoff = max_date - pd.Timedelta(days=90)
    df_obs = master_df[master_df["Ngày Xuất"] <= cutoff]
    df_pred = master_df[master_df["Ngày Xuất"] > cutoff]

    customers_obs = df_obs["Khách hàng"].unique()
    customers_ret = df_pred["Khách hàng"].unique()
    model_df = pd.DataFrame({"Khách hàng": customers_obs})
    model_df["churn"] = np.where(model_df["Khách hàng"].isin(customers_ret), 0, 1)

    snaps_date2 = cutoff + pd.Timedelta(days=1)
    Customer_Seg = df_obs.groupby("Khách hàng").agg(
        recency=("Ngày Xuất", lambda d: (snaps_date2 - d.max()).days),
        frequency=("Mã", "count"),
        monetary=("Tiền Xuất", "sum")
    ).reset_index()

    monetary_stats = df_obs.groupby("Khách hàng")["Tiền Xuất"].agg(["mean","std","max","min"]).reset_index()
    monetary_stats.columns = ["Khách hàng","monetary_mean","monetary_std","monetary_max","monetary_min"]

    lifetime = df_obs.groupby("Khách hàng")["Ngày Xuất"].agg(["min","max"]).reset_index()
    lifetime["lifetime_days"] = (lifetime["max"] - lifetime["min"]).dt.days

    def purchase_frequency_days(dates):
        dates = dates.sort_values()
        if len(dates) < 2:
            return 0
        return (dates.diff().dt.days).mean()

    purchase_gaps = df_obs.groupby("Khách hàng")["Ngày Xuất"].apply(purchase_frequency_days).reset_index()
    purchase_gaps.rename(columns={"Ngày Xuất": "purchase_frequency_days"}, inplace=True)

    features_df = (
        Customer_Seg
        .merge(monetary_stats, on="Khách hàng", how="left")
        .merge(lifetime[["Khách hàng","lifetime_days"]], on="Khách hàng", how="left")
        .merge(purchase_gaps, on="Khách hàng", how="left")
        .fillna(0)
    )

    model_df = model_df.merge(features_df, on="Khách hàng", how="left").fillna(0)

    return customer_summary, model_df

with st.spinner("Tính RFM và chuẩn bị dữ liệu model..."):
    customer_summary, model_df = prepare_rfm_and_modeldata(master_df)

# --- TABS: Data | RFM | Model | Customer ---
tab1, tab2, tab3, tab4 = st.tabs(["Data", "RFM", "Model", "Customer"])

# -------------------- TAB 1: Data --------------------
with tab1:
    st.header("📄 Data")
    st.write("Danh sách sheet trong file:")
    st.write(sheet_names)
    st.write("Kích thước dữ liệu sau tiền xử lý:")
    st.write(master_df.shape)
    st.dataframe(master_df.head(100))

# -------------------- TAB 2: RFM --------------------
with tab2:
    st.header("📊 RFM & Phân khúc")
    st.write("Một vài dòng kết quả RFM:")
    st.dataframe(customer_summary.head(100))

    count_by_segment = customer_summary["Customer_Segmentation"].value_counts().reset_index()
    count_by_segment.columns = ["PhânKhúc", "Số lượng"]

    st.subheader("📈 Biểu đồ số lượng theo phân khúc")
    fig, ax = plt.subplots(figsize=(8,5))
    sns.barplot(x="Số lượng", y="PhânKhúc", data=count_by_segment, ax=ax)
    st.pyplot(fig)

    st.subheader("🟢 Biểu đồ tròn phân khúc")
    fig2, ax2 = plt.subplots(figsize=(5,5))
    ax2.pie(count_by_segment["Số lượng"], labels=count_by_segment["PhânKhúc"], autopct="%1.1f%%")
    ax2.axis("equal")
    st.pyplot(fig2)

    # Option: show full segmentation counts
    with st.expander("🔎 Xem số lượng khách theo phân khúc (bảng)"):
        st.dataframe(count_by_segment)

# -------------------- TAB 3: Model --------------------
with tab3:
    st.header("🔮 Dự đoán Churn (Logistic Regression)")

    # Chuẩn bị X,y
    feature_cols = [c for c in model_df.columns if c not in ["Khách hàng","churn"]]
    if len(feature_cols) == 0:
        st.error("Không có feature để huấn luyện. Kiểm tra dữ liệu đầu vào.")
    else:
        X = model_df[feature_cols]
        y = model_df["churn"]

        if len(X) < 10:
            st.warning("Số lượng khách hàng để train khá nhỏ — kết quả có thể không ổn định.")

        # Cho phép user chọn retrain hay không
        retrain = st.checkbox("🔁 Retrain model bây giờ", value=True)
        if retrain:
            with st.spinner("Đang huấn luyện model..."):
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
                lr_model = LogisticRegression(max_iter=1000, class_weight="balanced")
                lr_model.fit(X_train, y_train)
                y_pred = lr_model.predict(X_test)
                y_proba = lr_model.predict_proba(X_test)[:,1]

            st.subheader("📌 Kết quả Logistic Regression")
            conf = confusion_matrix(y_test, y_pred)
            st.write("### 🔶 Confusion Matrix")
            st.dataframe(pd.DataFrame(
                conf,
                index=["Thực tế: Không churn (0)", "Thực tế: Churn (1)"],
                columns=["Dự đoán: Không churn (0)", "Dự đoán: Churn (1)"]
            ))

            st.write("### 📄 Classification Report")
            report = classification_report(y_test, y_pred, target_names=["No Churn (0)", "Churn (1)"], output_dict=True)
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(report_df.style.format({
                'precision': "{:.2f}",
                'recall': "{:.2f}",
                'f1-score': "{:.2f}",
                'support': "{:.0f}"
            }))

            auc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test))>1 else np.nan
            st.write(f"### 💠 AUC-ROC: **{auc:.4f}**" if not np.isnan(auc) else "### 💠 AUC-ROC: Không thể tính (một lớp)")

            # pct_return
            model_df["pct_return"] = lr_model.predict_proba(X)[:,0] * 100
            model_df["pct_return"] = model_df["pct_return"].round(2)
            st.subheader("📌 % Khách quay lại dự đoán (một vài dòng)")
            st.dataframe(model_df[["Khách hàng","churn","pct_return"]].head())
        else:
            st.info("Bỏ chọn retrain => không huấn luyện model. Bạn vẫn có thể xem dữ liệu nguồn trong tab Data/RFM.")

# -------------------- TAB 4: Customer --------------------
with tab4:
    st.header("🔎 Xem chi tiết khách hàng được mô hình dự đoán (từ file final_result.csv)")

    FINAL_FILE = Path("final_result.csv")

    if not FINAL_FILE.exists():
        st.error(f"Không tìm thấy file final_result.csv tại {FINAL_FILE.resolve()}")
        st.stop()

    # Load file final_result.csv
    final_df = pd.read_csv(FINAL_FILE, encoding="utf-8-sig")

    st.write("📄 Dữ liệu final_result.csv (5 dòng đầu):")
    st.dataframe(final_df.head())

    # --- Dropdown & Text Search ---
    st.write("Nhập hoặc chọn tên khách hàng:")

    cust_select = st.selectbox("Chọn khách hàng (gợi ý):", 
                               options=[""] + sorted(final_df["Khách hàng"].unique().tolist()))

    cust_text = st.text_input("Hoặc nhập tên Khách hàng (exact match):")

    cust = cust_text.strip() if cust_text.strip() != "" else (cust_select if cust_select != "" else None)

    if cust:
        row = final_df[final_df["Khách hàng"] == cust]

        if not row.empty:
            st.subheader("📌 Thông tin chi tiết dự đoán khách hàng")
            st.dataframe(row.set_index("Khách hàng"))

        else:
            st.warning("❌ Không tìm thấy khách hàng này trong final_result.csv")


