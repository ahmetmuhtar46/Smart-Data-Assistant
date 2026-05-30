import streamlit as st
import pandas as pd
import numpy as np
import io
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import google.generativeai as genai
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
import plotly.graph_objects as go
import warnings
import pickle
import pmdarima as pm
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# statsmodels.tsa.arima.model import ARIMA satırını silebilirsin.
warnings.filterwarnings("ignore") # İstatistiksel uyarıları arayüzde gizlemek için
st.markdown("""
    <style>
    [data-testid="stMetricValue"] {
        font-size: 25px;
        color: #0083B8;
    }
    </style>
    """, unsafe_allow_html=True)


st.set_page_config(page_title="Smart Data Assistant", layout="wide")


@st.cache_data   #dosyayı okuduktan sonra önbelleğe kayıt
def load_data(file, file_name):
    if file_name.endswith('.csv'):
        df = pd.read_csv(file)
    elif file_name.endswith(('.xls', '.xlsx')):
        df = pd.read_excel(file)
    # Sütun isimlerindeki gizli boşlukları temizle
    df.columns = df.columns.str.replace('\n', ' ', regex=False)
    return df

def calculate_data_health(df):
    """Veri setinin sağlığını 100 üzerinden puanlar."""
    score = 100
    penalties = []

    total_cells = df.size
    total_rows = df.shape[0]

    # 1. Eksik Veri (Missing Data) Cezası
    missing_count = df.isnull().sum().sum()
    missing_pct = (missing_count / total_cells) * 100
    if missing_pct > 0:
        penalty = max(1, min(40, int(missing_pct * 2)))  # En az 1, en fazla 40 puan
        score -= penalty
        penalties.append(f"Eksik Veriler: Toplam hücrelerin %{missing_pct:.1f}'i boş ( -{penalty} Puan )")

    # 2. Yinelenen (Kopya) Satır Cezası
    duplicate_count = df.duplicated().sum()
    duplicate_pct = (duplicate_count / total_rows) * 100
    if duplicate_pct > 0:
        penalty = max(1, min(20, int(duplicate_pct * 1.5)))  # En az 1, en fazla 20 puan
        score -= penalty
        penalties.append(f"Kopya Satırlar: Satırların %{duplicate_pct:.1f}'i birebir aynı ( -{penalty} Puan )")

    # 3. Aykırı Değer (Outlier) Cezası
    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) > 0:
        outlier_count = 0
        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = df[(df[col] < (Q1 - 1.5 * IQR)) | (df[col] > (Q3 + 1.5 * IQR))]
            outlier_count += len(outliers)

        total_num_cells = len(numeric_cols) * total_rows
        outlier_pct = (outlier_count / total_num_cells) * 100
        if outlier_pct > 0:
            penalty = max(1, min(40, int(outlier_pct * 1.5)))  # En az 1, en fazla 40 puan
            score -= penalty
            penalties.append(f"Aykırı Değerler: Sayısal verilerin %{outlier_pct:.1f}'i istatistiksel sınırların dışında ( -{penalty} Puan )")

    # Puanı 0 ile 100 arasında sınırla
    score = max(0, min(100, score))
    return score, penalties


# --- 1. Veri Yükleme Modülü ---
def initialize_data():
    st.title("📊 Smart Data Assistant")
    st.markdown("""
    **Welcome to the Data Analysis and Machine Learning Platform.**

    This platform allows you to clean, visualize, and build predictive models from your dataset without writing code. Follow these steps to get started:

    1. **Upload Data:** Drag and drop your `.csv` or `.xlsx` file into the area below.
    2. **Clean Data:** Navigate to the *Data Cleaning* tab in the left sidebar to handle missing or outlier values.
    3. **Analyze & Model:** Perform Machine Learning, Time Series, or AI-powered analysis on your cleaned dataset.
    """)
    st.divider()

    # File uploader
    # sadece csv ve xlsx istediğimiz için typeda onları belirterek fonksiyonu kısıtladık.
    # ilerde  accept_multiple_files eklenebilir buraya
    uploaded_file = st.file_uploader("Choose a data file to work with:", type=["csv", "xlsx"])

    if uploaded_file is not None:
        try:
            # Yüklenen dosyanın adını ve boyutunu birleştirip benzersiz bir kimlik (ID) oluşturuyoruz
            file_id = f"{uploaded_file.name}_{uploaded_file.size}"

            # Eğer RAM'de dosya kaydı yoksa VEYA yüklenen dosya eskisinden farklıysa RAM'i güncelle:
            if 'last_uploaded_file' not in st.session_state or st.session_state['last_uploaded_file'] != file_id:
                df = load_data(uploaded_file, uploaded_file.name)
                st.session_state['current_data'] = df
                st.session_state['last_uploaded_file'] = file_id
                st.success(f"New dataset ({uploaded_file.name}) loaded successfully!")
            else:
                st.success("Current dataset is in use.")

            return True
        except Exception as e:
            st.error(f"An error occurred while reading the file: {e}")
            return False
    return False


#  2. Veri Keşfi ve Temizleme Modülü
def data_exploration_and_cleaning():
    df = st.session_state['current_data']

    st.subheader("🔍 Data Exploration")

    # --- DATA HEALTH SCORE (VERİ SAĞLIĞI) ---
    score, penalties = calculate_data_health(df)

    st.markdown("### 🏥 Data Health Score")
    health_col1, health_col2 = st.columns([1, 2])

    with health_col1:
        # Puanın rengini ve durumunu belirle
        if score >= 90:
            status = "Excellent 🟢"
        elif score >= 70:
            status = "Good 🟡"
        else:
            status = "Poor 🔴"

        st.metric(label="Overall Data Quality", value=f"{score} / 100", delta=status, delta_color="off")
        st.progress(score / 100)  # İlerleme çubuğu

    with health_col2:
        if score == 100:
            st.success("✨ Tebrikler! Veri setiniz tamamen temiz ve makine öğrenmesi modelleri için hazır.")
        else:
            st.warning("⚠️ Veri setinizde analiz kalitesini düşürebilecek bazı sorunlar tespit edildi:")
            for p in penalties:
                st.write(f"- {p}")

    st.divider()


    tab1, tab2, tab3 = st.tabs(["Data Preview", "Data Summary", "Missing Values"])

    with tab1:
        # tabloyu uzunluğunu kısa tutmak için use_container_width=False kullanıldı.
        st.dataframe(df.head(), use_container_width=False)
        # df.shape metodu her zaman verinin (satır_sayısı,sütun_sayısı) şeklinde verir.
        # o yüzden df.shape[0] ve df.shape[1] olarak kullanıldı.
        st.write(f"**Dataset Shape:** {df.shape[0]} rows and {df.shape[1]} columns.")

    with tab2:
        st.write("Descriptive statistics for numeric columns:")
        # df describe bütün sayısal süünlar için ortalam değerleri vs hesaplar.
        st.dataframe(df.describe(), use_container_width=False)

    with tab3:
        st.write("Number of missing values per column:")
        st.dataframe(df.isnull().sum(), use_container_width=False)

    st.divider()

    # --- DATA CLEANING SECTION ---
    st.subheader("🛠️ Data Cleaning Tool")

    col1, col2 = st.columns(2)

    # 1. Eksik Veri (Missing Values) Yönetimi
    with col1:
        st.write("**1. Missing Values Handling**")
        if df.isnull().sum().sum() > 0:
            st.warning("⚠️ Missing values detected!")
            clean_option = st.radio(
                "Action for missing values:",
                ("Do nothing", "Drop rows", "Fill (Mean/Mode)"),
                key="missing_radio",
                help="Eksik (NaN) veriler için eylem seçin: 'Drop rows' satırı tamamen siler, 'Fill' ise eksik yerleri otomatik olarak ortalama veya mod değerleriyle doldurur."
            )

            if st.button("Apply Missing Value Fix"):
                if clean_option == "Drop rows":
                    # satırda tek bir boşluk varsa bile bütün satırı silen metod dropna()
                    st.session_state['current_data'] = df.dropna()
                    st.success("Rows dropped! Refreshing...")
                    st.rerun() # sayfayı yeniler
                elif clean_option == "Fill (Mean/Mode)":
                    # 1. Sayısal sütunları ortalama (mean) ile doldur
                    numeric_cols = df.select_dtypes(include=np.number).columns
                    if len(numeric_cols) > 0:
                        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

                    # 2. Kategorik (metin) sütunları mod (en sık geçen değer) ile doldur
                    categorical_cols = df.select_dtypes(exclude=np.number).columns
                    if len(categorical_cols) > 0:
                        for col in categorical_cols:
                            # mode() fonksiyonu birden fazla değer döndürebilir, bu yüzden her zaman ilkini ([0]) alıyoruz.
                            if not df[col].mode().empty:
                                df[col] = df[col].fillna(df[col].mode()[0])

                    st.session_state['current_data'] = df
                    st.success("Values filled! Refreshing...")
                    st.rerun()
        else:
            st.success("✨ No missing values.")

    # 2. Aykırı Değer (Outliers) Yönetimi
    with col2:
        st.write("**2. Outlier Detection (IQR Method)**")
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()  #sadece sayısal sütunlarda outlier aramak için

        if len(numeric_cols) > 0:
            outlier_col = st.selectbox("Select column to check for outliers:", numeric_cols)

            # IQR (Çeyrekler Açıklığı) Hesaplama Mantığı
            Q1 = df[outlier_col].quantile(0.25)  # Verinin %25'lik dilimi
            Q3 = df[outlier_col].quantile(0.75)  # Verinin %75'lik dilimi
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR  # Alt sınır
            upper_bound = Q3 + 1.5 * IQR  # Üst sınır

            # Aykırı değerleri tespit et
            outliers = df[(df[outlier_col] < lower_bound) | (df[outlier_col] > upper_bound)]

            # IDE referans hatasını çözmek için ön tanımlama
            outlier_action = None

            if not outliers.empty:
                st.warning(f"⚠️ Found {len(outliers)} outliers in '{outlier_col}'.")
                outlier_action = st.radio(
                    "Action for outliers:",
                    ("Do nothing", "Cap outliers (Baskılama)", "Drop outlier rows"),
                    key="outlier_radio",
                    help="Baskılama (Cap): Aşırı yüksek/düşük değerleri sınır değerlere çeker. Silme: Aykırı değer barındıran satırı siler."
                )

                if st.button("Apply Outlier Fix"):
                    if outlier_action == "Drop outlier rows":
                        # EKSİK VERİLERİN (NaN) SİLİNMESİNİ ENGELLEYEN GÜVENLİ SATIR
                        st.session_state['current_data'] = df[
                            (df[outlier_col] >= lower_bound) & (df[outlier_col] <= upper_bound) | df[
                                outlier_col].isna()]
                        st.success("Outliers dropped! Refreshing...")
                        st.rerun()
                    elif outlier_action == "Cap outliers (Baskılama)":
                        # Uç değerleri alt ve üst sınırlara eşitliyoruz
                        df[outlier_col] = np.where(df[outlier_col] < lower_bound, lower_bound, df[
                            outlier_col])  # np.where(koşul, doğruysa_bunu_yap, yanlışsa_bunu_yap) mantığıyla çalışır.
                        df[outlier_col] = np.where(df[outlier_col] > upper_bound, upper_bound, df[
                            outlier_col])  # np.where(koşul, doğruysa_bunu_yap, yanlışsa_bunu_yap) mantığıyla çalışır.
                        st.session_state['current_data'] = df
                        st.success("Outliers capped! Refreshing...")
                        st.rerun()
            else:
                st.success(f"✨ No outliers in '{outlier_col}'.")
        else:
            st.info("No numeric columns to check.")

    st.divider()

    # 3. Kopya Satır (Duplicate) Yönetimi
    st.write("**3. Duplicate Rows (Kopya Satırlar) Yönetimi**")
    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:
        st.warning(f"⚠️ {duplicate_count} adet birebir aynı olan kopya satır tespit edildi!")
        if st.button("Drop Duplicate Rows",
                     help="Veri setindeki kopya satırları silerek sadece tekil olanları bırakır."):
            st.session_state['current_data'] = df.drop_duplicates()
            st.success("Kopya satırlar temizlendi! Sayfa yenileniyor...")
            st.rerun()
    else:
        st.success("✨ Kopya satır bulunmuyor.")


# --- 3. Yan Menü (Sidebar) Filtreleme ---
# --- 3. Yan Menü (Sidebar) Filtreleme ---
def sidebar_filtering():
    df = st.session_state['current_data']
    st.sidebar.header("🎯 Advanced Filtering")
    st.sidebar.write("Filter your data dynamically:")

    # --- 1. SATIR (ROW) FİLTRELEME ---
    st.sidebar.markdown("1. Row Filtering ")
    total_rows = len(df)

    # Kullanıcı başlangıç ve bitiş satırını (index) seçer
    row_range = st.sidebar.slider(
        "Select Row Range (Start - End):",
        min_value=0,
        max_value=total_rows,
        value=(0, total_rows),
        step=10 if total_rows > 100 else 1,
        help="Büyük veri setlerinde performansı artırmak için satır aralığını daraltabilirsiniz."
    )

    # Veriyi seçilen satır aralığına göre kırp
    df_filtered = df.iloc[row_range[0]:row_range[1]]

    # --- 2. SÜTUN (DEĞER) FİLTRELEME (ÇOKLU SEÇİM) ---
    st.sidebar.markdown("2. Value Filtering ")

    # tolist() elde ettiğimiz pandas indexi python listesine çevirdi
    numeric_columns = df_filtered.select_dtypes(include=np.number).columns.tolist()

    # sayısal sütun yoksa filtreme menüsünü hiç göstermemesi için ife soktuk.
    if numeric_columns:
        # BURASI DEĞİŞTİ: Artık tek seçim (selectbox) yerine çoklu seçim (multiselect) var
        selected_filter_cols = st.sidebar.multiselect(
            "Select numeric columns to filter:",
            numeric_columns,
            help="Aynı anda birden fazla sütunu seçerek üst üste filtreleme yapabilirsiniz."
        )

        # Seçilen HER BİR sütun için ayrı bir slider oluştur ve veriyi kümülatif olarak daralt
        for filter_column in selected_filter_cols:
            min_val = float(df_filtered[
                                filter_column].min())  # ikisininde veri tipi aynı olması gerekiyor o yüzden float() ile floata çevirdik.
            max_val = float(df_filtered[filter_column].max())

            if min_val < max_val:  # sütundaki tüm değerlerin farklı olup olmadığına bakıldı
                selected_range = st.sidebar.slider(  # kaydırıcı oluşturuldu.
                    f"Range for {filter_column}:",
                    min_val, max_val, (min_val, max_val)  # selectedrange[0] ve selectedrange[1] burda atanıyor
                )

                # Her döngüde veriyi bir önceki filtrenin üzerine ekleyerek daraltıyoruz
                df_filtered = df_filtered[(df_filtered[filter_column] >= selected_range[0]) & (
                            df_filtered[filter_column] <= selected_range[1])]

    # Kullanıcıya güncel durumu bildir
    st.sidebar.success(f"✅ Active Data: {len(df_filtered)} / {total_rows} rows.")
    return df_filtered


# --- 4. Veri Dışa Aktarma Modülü ---
def export_data(df):
    st.divider()
    st.write("You can download the current (filtered & cleaned) dataset using the buttons below:")

    # butonları yanyana koyduk.
    dl_col1, dl_col2 = st.columns(2)

    with dl_col1:
        csv = df.to_csv(index=False).encode('utf-8')   #df.to_csv  df.to_excel python içindeki veriyi dışarı vermek için kullanılır
        st.download_button(label="💾 Download as CSV", data=csv, file_name="cleaned_data.csv", mime="text/csv")

    with dl_col2:
        # dosyayı ramde tutmak için.
        buffer = io.BytesIO()
        # hazırlanacak exceli buffera yazmak için
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:   #veriyi excel olarak örebilmesi için openpyxl motorunu kulalndırdım.
            df.to_excel(writer, index=False, sheet_name='Cleaned_Data')
        st.download_button(label="📊 Download as Excel",
                           data=buffer.getvalue(),
                           file_name="cleaned_data.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def visualization_module(df):
    st.divider()
    st.subheader("📈 Interactive Data Visualization")

    if df.empty:
        st.error("No data available to plot based on the current filter!")
        return

    if len(df) > 1000:
        st.info(
            f"💡 Dataset has {len(df)} rows. Large datasets can make charts unreadable. You can limit the rows below.")
        row_limit = st.slider("Max rows to display:", min_value=50, max_value=len(df), value=1000, step=50)
        df = df.head(row_limit)

    columns = df.columns.tolist()

    # --- 1. KISIM: TEMEL GRAFİKLER (X ve Y Ekseni Gerektirenler) ---
    st.markdown("### 📊 Basic Visualizations")

    col1, col2, col3 = st.columns(3)
    with col1:
        x_axis = st.selectbox(
            "Select X-axis:",
            columns, # all_columns hatası düzeltildi
            help="Grafiğin yatay (alt) eksenine yerleştirilecek sütunu belirler."
        )
    with col2:
        y_axis = st.selectbox(
            "Select Y-axis:",
            columns, # all_columns hatası düzeltildi
            help="Grafiğin dikey (yan) eksenine yerleştirilecek sütunu belirler."
        )
    with col3:
        basic_charts = st.multiselect(
            "Select Basic Chart(s):",
            ["Line Chart", "Bar Chart", "Scatter Plot", "Area Chart", "Pie Chart", "Box Plot", "Histogram"],
            default=["Line Chart"],
            help="Çizdirmek istediğiniz grafik türlerini seçin. Aynı anda birden fazla grafik ekleyebilirsiniz."
        )

    # Temel grafiklerin çizimi
    for chart_type in basic_charts:
        st.markdown(f"#### {chart_type}")

        # Hata Yönetimi 1: Y ekseni sayısal olması gereken grafikler (Histogram ve Box Plot hariç)
        needs_numeric_y = chart_type not in ["Histogram", "Box Plot"]
        if needs_numeric_y and not pd.api.types.is_numeric_dtype(df[y_axis]):
            st.warning(f"⚠️ Cannot plot {chart_type} because the selected Y-axis ({y_axis}) is not numeric.")
            continue

        # Hata Yönetimi 2: Eksik veri kontrolü (Histogram hariç)
        needs_clean_axes = chart_type not in ["Histogram"]
        if needs_clean_axes and (df[x_axis].isnull().any() or df[y_axis].isnull().any()):
            st.warning(f"⚠️ There are missing values in the selected axes for {chart_type}. Please clean the data.")
            continue

        try:
            if chart_type == "Line Chart":
                fig = px.line(df, x=x_axis, y=y_axis, title=f"{y_axis} over {x_axis}", markers=True)      # px.line px.chart vs. plotly kütüphanesi. veri setini ve eksen koordinatlarını alarak
                st.plotly_chart(fig, use_container_width=True)                                            #grafiğin vektörel yapısı oluşuyor. fig adlı objeye atıyoruz
                                                                                                          # st.plotly_chart fig objesini alır ve tarayıcıda render eder.

            elif chart_type == "Bar Chart":
                fig = px.bar(df, x=x_axis, y=y_axis, title=f"{y_axis} by {x_axis}")
                st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Scatter Plot":
                fig = px.scatter(df, x=x_axis, y=y_axis, title=f"Scatter Plot: {y_axis} vs {x_axis}")
                st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Area Chart":
                fig = px.area(df, x=x_axis, y=y_axis, title=f"Area Chart: {y_axis} over {x_axis}")
                st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Pie Chart":
                fig = px.pie(df, names=x_axis, values=y_axis, title=f"Pie Chart: {y_axis} distribution by {x_axis}")
                st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Box Plot":
                fig = px.box(df, x=x_axis, y=y_axis, title=f"Box Plot: {y_axis} grouped by {x_axis}")
                st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Histogram":
                fig = px.histogram(df, x=x_axis, title=f"Histogram Distribution of {x_axis}")
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"An error occurred while generating {chart_type}: {e}")

    st.divider()

    # --- 2. KISIM: GELİŞMİŞ GRAFİKLER (Tüm Veri Setini Kullananlar) ---
    st.markdown("### 🌐 Advanced Dataset Visualizations")
    st.info("💡 These charts automatically analyze all numeric data. No axis selection required.")

    advanced_charts = st.multiselect(
        "Select Advanced Chart(s):",
        ["Correlation Heatmap", "Scatter Matrix", "Parallel Coordinates"]
    )

    # Gelişmiş grafiklerin çizimi
    for chart_type in advanced_charts:
        st.markdown(f"#### {chart_type}")

        try:
            numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

            # Bu grafikler için tabloda en az 2 sayısal sütun olması şart
            if len(numeric_columns) < 2:
                st.warning(f"⚠️ Need at least two numeric columns to generate {chart_type}.")
                continue

            if chart_type == "Correlation Heatmap":
                corr_matrix = df[numeric_columns].corr()
                fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r")
                st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Scatter Matrix":
                fig = px.scatter_matrix(df, dimensions=numeric_columns, title="Scatter Matrix")
                fig.update_traces(diagonal_visible=False)
                st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Parallel Coordinates":
                fig = px.parallel_coordinates(df, dimensions=numeric_columns,
                                              color=numeric_columns[0],
                                              color_continuous_scale=px.colors.diverging.Tealrose)
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"An error occurred while generating {chart_type}: {e}")



# --- 6. Makine Öğrenmesi Modülü
# --- 6. Makine Öğrenmesi Modülü
def machine_learning_module(df):
    st.divider()
    st.subheader("🤖 Machine Learning: Predictive Analytics & Clustering")

    # Artık sadece sayısal değil, TÜM sütunları seçime açıyoruz
    all_columns = df.columns.tolist()

    if len(all_columns) > 1:
        st.write("Train a model to predict a target variable or find hidden patterns.")

        # Problem türünü seçtiriyoruz
        task_type = st.radio(
            "Select Problem Type:",
            ("Regression (Predicting a continuous number, e.g., price, temperature)",
             "Classification (Predicting a category/class, e.g., yes/no, spam/not spam)",
             "Clustering (Grouping data without a target variable, e.g., K-Means)")
        )

        # --- GÖZETİMSİZ ÖĞRENME (K-MEANS) DALI ---
        if task_type.startswith("Clustering"):
            st.write("Group your data into distinct clusters based on similarity. No target variable (Y) is needed.")

            # Kümeleme için X eksenlerini (Özellikleri) seçtiriyoruz
            feature_cols = st.multiselect("Select Feature Variables to Cluster (X):", all_columns,
                                          default=all_columns[:2] if len(all_columns) > 1 else all_columns)

            # Kullanıcıdan Kaç Küme (K) istediğini alıyoruz
            k_clusters = st.slider("Select Number of Clusters (K):", min_value=2, max_value=10, value=3)

            if st.button("Train Clustering Model"):
                if not feature_cols or len(feature_cols) < 2:
                    st.warning("⚠️ Please select at least two feature variables for clustering.")
                else:
                    try:
                        X = df[
                            feature_cols].copy()  # orijinal veri setimizde değişiklik olmaması için X değişkenine kopyaladık.

                        if X.isnull().any().any():  # dataframede boş değer olup olmadığını satır ve sütündda kontrol eder.
                            st.error(
                                "⚠️ Data contains missing values. Please clean it from the 'Data Cleaning Tool' first.")
                            return

                        # Sayısal ve Kategorik Sütunları Ayır
                        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
                        categorical_features = X.select_dtypes(include=['object', 'category']).columns

                        # K-Means mesafelere duyarlı olduğu için veriyi standardize etmek (ölçeklendirmek) gerek
                        # ve Kategorik verileri sayıya çevir
                        preprocessor = ColumnTransformer(
                            transformers=[
                                ('num', StandardScaler(), numeric_features),
                                # verileri belli bir değer aralığına sokuyorki sayısal değerler arası fark çoksa aynı ölçekte karşılaştırabilelim.
                                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
                                # metin tabanlı sütünları alır ve 1 ve 0lara dönüştürür.
                            ])

                        # Modeli Eğit (Boru Hattı / Pipeline kullanarak)
                        pipeline = Pipeline(steps=[
                            ('preprocessor', preprocessor),
                            ('kmeans', KMeans(n_clusters=k_clusters, random_state=42, n_init='auto'))
                            # Scikit kütüp modelleme fonksiyonu  k_clusters değer sliderdan gelen değer. random state 42 verdikki hep aynı yerlerden kümeleme başlasın.
                        ])

                        clusters = pipeline.fit_predict(X)
                        # fit öğrenme aşamasıdır. merkezleri günceller.   #n_init i autoya atayarak ideal küme bulma işlemini bitirene kadar yapmasını sağlar
                        # predict veri setindeki noktaların hangi kümeye ait olduğuna karar verir.
                        # işlem sonunda üretilen sadece sayılardan oluşan bir listedir. Örneğin: [0, 1, 1, 2, 0, ...]  bunlar veri setindeki satırların hangi kümeye ait olduğunu gösteriyor.

                        # Kümeleri orijinal veriye ekle
                        df_result = df.copy()
                        # Görselleştirmede ayrık renkler kullanması için sayıları string'e çeviriyoruz ("1", "2" gibi)
                        df_result['Cluster'] = clusters.astype(str)  # df_resulta "Cluster"  sütunu ekliyoruz.
                        # Görselleştirmede ayrık renkler kullanması için clusters daki sayıları astype(str) kullanarak  string'e çeviriyoruz ("1", "2" gibi)
                        st.success(f"✅ Data successfully grouped into {k_clusters} clusters!")

                        # Görselleştirme: İlk 2 özellik seçildiyse 2D, 3 veya daha fazlaysa 3D grafik çizdir
                        if len(feature_cols) == 2:
                            fig = px.scatter(df_result, x=feature_cols[0], y=feature_cols[1], color='Cluster',
                                             title="K-Means Clustering (2D View)")
                        else:
                            fig = px.scatter_3d(df_result, x=feature_cols[0], y=feature_cols[1], z=feature_cols[2],
                                                color='Cluster',
                                                title="K-Means Clustering (3D Preview of first 3 features)")

                        st.plotly_chart(fig, use_container_width=True)

                        st.info("""
                        💡 **What are you looking at?**
                        The K-Means algorithm found hidden patterns in your data and grouped similar data points into the same color (cluster). 
                        You can use this for customer segmentation, anomaly detection, or discovering natural groups in your dataset.
                        """)

                    except Exception as e:
                        st.error(f"An error occurred during clustering: {e}")

        # --- GÖZETİMLİ ÖĞRENME (REGRESYON VE SINIFLANDIRMA) DALI ---
        else:
            ml_col1, ml_col2 = st.columns(2)
            with ml_col1:
                target_col = st.selectbox("Select Target Variable (Y) to predict:", all_columns,
                                          help="Modelin tahmin etmeye çalışacağı ana değişken. Regresyon için sayısal, Sınıflandırma için kategorik olmalıdır.")
            with ml_col2:
                feature_options = [col for col in all_columns if
                                   col != target_col]  # y ekseninde seçtiğimiz column hariç bütün columnları seçmemizi sağlıyor otomatik.
                feature_cols = st.multiselect("Select Feature Variables (X):", feature_options,
                                              # col kendi uydurduğum bir geçici değişken
                                              default=feature_options)
                # TRAİN MODEL HAZIRLIK

                # Kullanıcının anlık seçimlerinin kimliğini oluştur.
                current_ml_setup = f"{task_type}_{target_col}_{feature_cols}"

                # Eğer seçimler değiştiyse hafızadaki 'eğitildi' bilgisini sıfırla
                if st.session_state.get('last_ml_setup') != current_ml_setup:
                    st.session_state['is_model_trained'] = False
                    st.session_state['last_ml_setup'] = current_ml_setup

            if st.button("Train Model"):
                st.session_state['is_model_trained'] = True

                # Butona bir kez basıldıysa (RAM'de True ise) bloğu hep açık tut
            if st.session_state.get('is_model_trained', False):
                if not feature_cols:
                    st.warning("⚠️ Please select at least one feature variable.")
                else:
                    try:
                        # 1. Veriyi X ve Y olarak ayır
                        X = df[feature_cols].copy()
                        y = df[target_col].copy()

                        # Temizlenmemiş eksik veri varsa modeli çökertmemek için kontrol
                        if X.isnull().any().any() or y.isnull().any():
                            st.error(
                                "⚠️ Data contains missing values. Please clean the data from the 'Data Cleaning Tool' first.")
                            return

                        # Sayısal ve Kategorik Sütunları Ayır
                        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
                        categorical_features = X.select_dtypes(include=['object', 'category']).columns

                        # 2. X içindeki kategorik (metin) değişkenleri sayılara çevir (One-Hot Encoding)
                        preprocessor = ColumnTransformer(
                            transformers=[
                                ('num', 'passthrough', numeric_features),
                                ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
                                # metin tabanlı sütunları 1 ve 0lara dönüştürür. (canlıda çökmemesi için ignore seçildi).
                            ])

                        # --- REGRESYON ---
                        if task_type.startswith("Regression"):
                            if not pd.api.types.is_numeric_dtype(
                                    y):  # api.types veri tiplerini kontrol etmek için kullanılır.
                                st.error(
                                    "⚠️ For Regression, the Target Variable (Y) MUST be numeric. Please change the target or select Classification.")
                                return

                            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                                                random_state=42)  # verinin %20 si test için ayrıldı.

                            # Boru Hattını Oluştur
                            pipeline = Pipeline(steps=[
                                ('preprocessor', preprocessor),
                                ('model', LinearRegression())  # scikit ten gelen linear regression algosu.
                            ])

                            pipeline.fit(X_train, y_train)
                            y_pred = pipeline.predict(X_test)

                            r2 = r2_score(y_test, y_pred)
                            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

                            st.success("✅ Regression Model trained successfully!")
                            res_col1, res_col2 = st.columns(2)
                            res_col1.metric("R² Score (Accuracy)", f"{r2:.4f}")
                            res_col2.metric("RMSE (Error)", f"{rmse:.4f}")

                            # --- XAI: Regresyon Özellik Önemi ---
                            st.markdown("#### 🧠 Model Explainability (Feature Importance)")

                            # Pipeline içindeki dönüştürülmüş yeni sütun isimlerini çekiyoruz
                            feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
                            clean_names = [name.split('__')[-1] for name in feature_names]

                            # Katsayıların mutlak değerini alarak kimin daha çok etki ettiğini buluyoruz
                            importance_df = pd.DataFrame({
                                'Feature': clean_names,
                                'Importance': np.abs(pipeline.named_steps['model'].coef_)
                            }).sort_values(by='Importance', ascending=True)

                            fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                                             title="Which features impacted the prediction the most?",
                                             color_discrete_sequence=['#0083B8'])
                            st.plotly_chart(fig_imp, use_container_width=True)

                            # --- MODELİ DIŞA AKTARMA (DOWNLOAD MODEL) ---
                            st.markdown("#### 💾 Export Trained Model")

                            # 1. RAM üzerinde sanal bir dosya (buffer) oluştur
                            buffer = io.BytesIO()

                            # 2. Eğitilmiş 'pipeline' objesini bu sanal dosyaya kaydet
                            pickle.dump(pipeline, buffer)

                            # 3. İndirme butonunu oluştur ve sanal dosyadaki veriyi kullanıcıya ver
                            st.download_button(
                                label="Download Regression Pipeline (.pkl)",
                                data=buffer.getvalue(),
                                file_name="regression_pipeline.pkl",
                                mime="application/octet-stream",
                                help="Bu dosyayı indirerek modeli sunucunuza veya başka bir Python scriptine entegre edebilirsiniz."
                            )

                            st.info("""
                            💡 **Regression Metrics:**
                            - **R² Score:** Varies between 0 and 1. Closer to 1 means the model explains the variance well.
                            - **RMSE:** Root Mean Squared Error. Shows the average distance between predicted and actual values. Lower is better.
                            """)

                        # --- SINIFLANDIRMA ---
                        else:
                            # Eğer Y hedef değişkeni kategorik (metin) ise, onu 0, 1, 2 gibi sayılara çevir
                            from sklearn.preprocessing import LabelEncoder
                            from sklearn.ensemble import RandomForestClassifier
                            from sklearn.metrics import accuracy_score

                            if not pd.api.types.is_numeric_dtype(y):
                                le = LabelEncoder()
                                y = le.fit_transform(y)
                            else:
                                # Y sayısal ama çok fazla farklı değeri varsa kullanıcıyı uyar
                                if y.nunique() > 20:
                                    st.warning(
                                        "⚠️ The selected Target Variable has many unique numbers. Are you sure this is a Classification problem and not Regression?")

                            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                            # Boru Hattını Oluştur
                            pipeline = Pipeline(steps=[
                                ('preprocessor', preprocessor),
                                ('model', RandomForestClassifier(random_state=42))
                                # Sınıflandırma için Random Forest kullanıyoruz
                            ])

                            pipeline.fit(X_train, y_train)
                            y_pred = pipeline.predict(X_test)

                            acc = accuracy_score(y_test, y_pred)

                            st.success("✅ Classification Model trained successfully!")
                            st.metric("Accuracy Score", f"{acc:.4f}")

                            # --- XAI: Sınıflandırma Özellik Önemi ---
                            st.markdown("#### 🧠 Model Explainability (Feature Importance)")

                            # Pipeline içindeki dönüştürülmüş yeni sütun isimlerini çekiyoruz
                            feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
                            clean_names = [name.split('__')[-1] for name in feature_names]

                            # Random Forest'ın kendi içinde hesapladığı önem derecelerini çekiyoruz
                            importance_df = pd.DataFrame({
                                'Feature': clean_names,
                                'Importance': pipeline.named_steps['model'].feature_importances_
                            }).sort_values(by='Importance', ascending=True)

                            fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                                             title="Which features drove the classification decision?",
                                             color_discrete_sequence=['#2CA02C'])
                            st.plotly_chart(fig_imp, use_container_width=True)

                            # --- MODELİ DIŞA AKTARMA (DOWNLOAD MODEL) ---
                            st.markdown("#### 💾 Export Trained Model")

                            # 1. RAM üzerinde sanal bir dosya (buffer) oluştur
                            buffer = io.BytesIO()

                            # 2. Eğitilmiş 'pipeline' objesini bu sanal dosyaya kaydet
                            pickle.dump(pipeline, buffer)

                            # 3. İndirme butonunu oluştur ve sanal dosyadaki veriyi kullanıcıya ver
                            st.download_button(
                                label="Download Classification Pipeline (.pkl)",
                                data=buffer.getvalue(),
                                file_name="classification_pipeline.pkl",
                                mime="application/octet-stream",
                                help="Bu dosyayı indirerek sınıflandırma modelinizi başka uygulamalara entegre edebilirsiniz."
                            )

                            st.info("""
                            💡 **Classification Metrics:**
                            - **Accuracy Score:** Represents the percentage of correct predictions out of all predictions made. 1.0 means 100% accurate predictions.
                            """)

                    except Exception as e:
                        st.error(f"An error occurred during model training: {e}")
    else:
        st.warning("Not enough columns to train a Machine Learning model. Need at least 2.")

# --- 7. Yapay Zeka (AI) Modülü ---
def ai_insights_module(df):
    st.divider()
    st.subheader("🧠 AI-Powered Data Interpretation")
    st.write("Let the Smart Assistant analyze your data summary and generate text-based insights.")

    try:
        API_KEY = st.secrets["GEMINI_API_KEY"]
    except:
        st.error("API Key not found in secrets.toml.")
        return

    if st.button("Generate Insights with AI"):
        with st.spinner(" AI is analyzing your data... Please wait."):
            try:
                # Gemini API Konfigürasyonu
                genai.configure(api_key=API_KEY)
                model = genai.GenerativeModel('models/gemini-2.5-flash')

                # --- KORUMA KALKANI (TOKEN YÖNETİMİ) ---
                max_cols = 15
                columns_list = df.columns.tolist()

                # Eğer sütun sayısı 15'ten büyükse sadece ilk 15'ini al
                columns_to_analyze = columns_list[:max_cols]

                # Analiz için orijinal veri setinin küçültülmüş bir kopyasını oluştur
                df_subset = df[columns_to_analyze]

                # Sadece bu küçültülmüş verinin özetlerini çıkar
                data_summary = df_subset.describe().to_string()
                missing_values = df_subset.isnull().sum().to_string()

                # Kullanıcıya verisinin kırpıldığını bildir
                if len(columns_list) > max_cols:
                    st.info(f"💡 Dataset is large. Analyzing the first {max_cols} columns to prevent API limits.")

                # LLM için Prompt Mühendisliği
                prompt = f"""
                You are an expert data analyst. I will provide you with the statistical summary of a dataset. 
                Do not write code. Just provide meaningful, business-oriented insights.

                Analyzed Columns: {columns_to_analyze}

                Missing Values Overview:
                {missing_values}

                Statistical Summary:
                {data_summary}

                Based on the data above, please provide:
                1. A brief overview of the dataset's general characteristics.
                2. 3 bullet points highlighting the most interesting trends, correlations, or anomalies visible in the summary.
                3. A quick recommendation on what the user should investigate further.
                4. Data Visualization Recommendations: Suggest 2-3 specific chart types (e.g., Scatter Plot, Bar Chart, Line Chart) that would be most effective for this dataset. Briefly explain which columns should be mapped to the X and Y axes for each chart.
                """

                # API'ye istek atma
                response = model.generate_content(prompt)

                # Sonucu arayüzde gösterme
                st.success("Analysis Complete!")
                st.markdown("### 📊 AI Data Report")
                st.write(response.text)

            except Exception as e:
                st.error(f"Failed to generate insights. Error: {e}")

# --- 8. PCA Modülü ---
def pca_module(df):
    st.divider()
    st.subheader("📉 Dimensionality Reduction (PCA)")
    st.write("Reduce high-dimensional data into 2D or 3D for easier visualization while preserving variance.")

    # Sadece sayısal sütunları alıyoruz
    pca_numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if len(pca_numeric_cols) > 2:
        pca_features = st.multiselect("Select Feature Variables for PCA (Choose at least 3):",
                                      pca_numeric_cols,
                                      default=pca_numeric_cols)

        if len(pca_features) < 3:
            st.warning("⚠️ Please select at least 3 numerical columns to see the benefit of dimensionality reduction.")
        else:
            pca_col1, pca_col2 = st.columns([1, 3])

            with pca_col1:
                n_components = st.radio("Select Target Dimensions:", (2, 3))
                apply_pca = st.button("Apply PCA")

            with pca_col2:
                if apply_pca:
                    try:
                        # 1. Veriyi izole et ve NaN değerleri temizle (PCA NaN kabul etmez)
                        pca_df = df[pca_features].dropna()

                        if pca_df.empty:
                            st.error("Selected columns contain too many missing values. Clean your data first.")
                        else:
                            # 2. Veriyi standardize et (PCA için kritik adım)
                            scaler = StandardScaler()
                            scaled_data = scaler.fit_transform(pca_df)

                            # 3. PCA modelini uygula
                            pca = PCA(n_components=n_components)
                            principal_components = pca.fit_transform(scaled_data)

                            # 4. Varyans açıklama oranını hesapla
                            explained_variance = np.sum(pca.explained_variance_ratio_) * 100

                            # 5. Sonuçları yeni bir DataFrame'e yaz
                            if n_components == 2:
                                pca_result_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
                                fig = px.scatter(pca_result_df, x='PC1', y='PC2',
                                                 title=f"2D PCA Scatter Plot (Explained Variance: {explained_variance:.2f}%)")
                            else:
                                pca_result_df = pd.DataFrame(data=principal_components,
                                                             columns=['PC1', 'PC2', 'PC3'])
                                fig = px.scatter_3d(pca_result_df, x='PC1', y='PC2', z='PC3',
                                                    title=f"3D PCA Scatter Plot (Explained Variance: {explained_variance:.2f}%)")

                            # Görseli ekrana bas
                            st.plotly_chart(fig, use_container_width=True)
                            st.success(
                                f"✅ PCA applied successfully! The selected components explain **{explained_variance:.2f}%** of the original data's variance.")

                    except Exception as e:
                        st.error(f"An error occurred during PCA computation: {e}")
    else:
        st.info("Not enough numerical columns to perform PCA. You need a highly dimensional dataset.")


# --- 9. Zaman Serisi Analizi (Time Series Forecasting) ---
def time_series_module(df):
    st.divider()
    st.subheader("📈 Time Series Forecasting (Auto-ARIMA)")
    st.write("Predict future values based on historical time-stamped or sequential data.")

    # Zaman ve hedef sütunları için seçim
    all_cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if len(numeric_cols) > 0:   # sayısal sütün yoksa boşa işlem yapmamak için
        ts_col1, ts_col2 = st.columns(2)
        with ts_col1:
            time_col = st.selectbox("Select Time/Sequence Column (X-Axis):", all_cols)
        with ts_col2:
            target_col = st.selectbox("Select Target Variable to Forecast (Y-Axis):", numeric_cols)

        # Geleceğe dönük kaç adım tahmin edileceğini seçtiren slider
        forecast_steps = st.slider("How many future steps to forecast?", min_value=1, max_value=50, value=10)

        # --- MEVSİMSELLİK ARAYÜZÜ ---
        st.markdown("### ⚙️ Model Parameters")
        use_seasonality = st.checkbox("Use Seasonality (Slower, but captures fluctuating trends)", value=True)
        seasonality_m = 1
        if use_seasonality:
            seasonality_m = st.number_input("Seasonality Period (e.g., 7 for Weekly, 12 for Monthly)", min_value=2,
                                            max_value=30, value=7)
        st.divider()

        if st.button("Generate Forecast"):
            try:
                # Veriyi izole et ve NaN değerleri temizle
                ts_data = df[[time_col, target_col]].dropna()
                y = ts_data[target_col].values

                if len(y) < 10:
                    st.error("⚠️ Not enough data points. ARIMA needs more historical data to make a reliable forecast.")
                    return

                with st.spinner(" Training Auto-ARIMA model... Optimizing parameters (this might take a few seconds)."):

                    # Eski sabit order=(5,1,0) yerine pmdarima ile en iyi p,d,q değerlerini otomatik buluyoruz
                    model = pm.auto_arima(
                        y,
                        seasonal=use_seasonality,
                        m=seasonality_m if use_seasonality else 1,
                        stepwise=True,
                        suppress_warnings=True,
                        error_action="ignore"
                    )
                    # Geleceği tahmin et (pmdarima'da forecast yerine predict(n_periods) kullanılır)
                    forecast = model.predict(n_periods=forecast_steps)

                    # Plotly ile Görselleştirme
                    fig = go.Figure()

                    # Geçmiş Veriler (Mavi Çizgi)
                    fig.add_trace(go.Scatter(
                        x=list(range(len(y))),
                        y=y,
                        mode='lines+markers',
                        name='Historical Data',
                        line=dict(color='#1f77b4')
                    ))

                    # Gelecek Tahminleri (Kırmızı Kesik Çizgi)
                    fig.add_trace(go.Scatter(
                        x=list(range(len(y), len(y) + forecast_steps)),
                        y=forecast,
                        mode='lines+markers',
                        name='Forecast (Prediction)',
                        line=dict(color='#d62728', dash='dash')
                    ))

                    fig.update_layout(
                        title=f"Auto-ARIMA Forecast for {target_col}",
                        xaxis_title="Time / Sequence Step",
                        yaxis_title=target_col,
                        hovermode="x unified"
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    st.success("✅ Forecast generated successfully!")
                    st.info("""
                    💡 **How to interpret this graph?**
                    - The **blue line** represents your actual historical data.
                    - The **red dashed line** represents the model's prediction for the future based on past trends.
                    - The X-axis shows the sequential steps (e.g., next 10 days, months, or rows).
                    """)

            except Exception as e:
                st.error(f"An error occurred during forecasting: {e}")
    else:
        st.warning("Not enough numeric columns available for forecasting.")


# --- ANA ÇALIŞTIRMA BLOĞU (MAIN ROUTING) ---
def main():
    # 1. Veri yüklendi mi kontrol et
    if initialize_data():
        df = st.session_state['current_data']# En tepeye Dashboard kartlarını ekleyelim
        st.title("📊 Smart Data Assistant")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Rows", df.shape[0])
        c2.metric("Total Columns ", df.shape[1])
        c3.metric("Missing values", df.isnull().sum().sum())
        st.divider()

        # --- SIDEBAR NAVIGATION ---
        st.sidebar.title(" Navigation")
        page = st.sidebar.radio("Select a Module:",
                                ["Data Cleaning & Exploration",
                                 "Data Visualization",
                                 "Machine Learning",
                                 "Time Series Analysis",
                                 "PCA & AI Insights"])

        # Filtering stays in the sidebar to work across all pages
        filtered_df = sidebar_filtering()

        # Routing to specific functions based on page selection
        if page == "Data Cleaning & Exploration":
            data_exploration_and_cleaning()
            export_data(filtered_df)  # Download button is here

        elif page == "Data Visualization":
            visualization_module(filtered_df)

        elif page == "Machine Learning":
            machine_learning_module(filtered_df)

        elif page == "Time Series Analysis":
            time_series_module(filtered_df)

        elif page == "PCA & AI Insights":
            pca_module(filtered_df)
            ai_insights_module(filtered_df)

if __name__ == "__main__":
    main()
