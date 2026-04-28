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
from statsmodels.tsa.arima.model import ARIMA
import warnings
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


# --- 1. Veri Yükleme Modülü ---
def initialize_data():
    st.title("📊 Data Analysis and Visualization Platform")
    st.write("Welcome! Please upload your dataset to begin analysis.")

    # File uploader
    # sadece csv ve xlsx istediğimiz için typeda onları belirterek fonksiyonu kısıtladık.
    # ilerde  accept_multiple_files eklenebilir buraya
    uploaded_file = st.file_uploader("Choose a data file", type=["csv", "xlsx"])

    if uploaded_file is not None:
        try:
            # Read the file
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith(('.xls', '.xlsx')):
                df = pd.read_excel(uploaded_file)

            # Clean hidden newlines in column names
            df.columns = df.columns.str.replace('\n', ' ', regex=False)

            # Veriyi ilk kez yüklüyorsak RAM'e (Session State) kaydet
            if 'current_data' not in st.session_state:
                st.session_state['current_data'] = df

            st.success("File successfully uploaded!")
            return True
        except Exception as e:
            st.error(f"An error occurred reading the file: {e}")
            return False
    return False


# --- 2. Veri Keşfi ve Temizleme Modülü ---
# --- 2. Veri Keşfi ve Temizleme Modülü ---
def data_exploration_and_cleaning():
    df = st.session_state['current_data']

    st.subheader("🔍 Data Exploration")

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
                key="missing_radio"
            )

            if st.button("Apply Missing Value Fix"):
                if clean_option == "Drop rows":
                    # satırda tek bir boşluk varsa bile bütün satırı silen metod dropna()
                    st.session_state['current_data'] = df.dropna()
                    st.success("Rows dropped! Refreshing...")
                    st.rerun()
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
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

        if len(numeric_cols) > 0:
            outlier_col = st.selectbox("Select column to check for outliers:", numeric_cols)

            # IQR (Çeyrekler Açıklığı) Hesaplama Mantığı
            Q1 = df[outlier_col].quantile(0.25)  # Verinin %25'lik dilimi
            Q3 = df[outlier_col].quantile(0.75)  # Verinin %75'lik dilimi
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR  # Alt sınır
            upper_bound = Q3 + 1.5 * IQR  # Üst sınır

            outliers = df[(df[outlier_col] < lower_bound) | (df[outlier_col] > upper_bound)]

            if not outliers.empty:
                st.warning(f"⚠️ Found {len(outliers)} outliers in '{outlier_col}'.")
                outlier_action = st.radio(
                    "Action for outliers:",
                    ("Do nothing", "Cap outliers (Baskılama)", "Drop outlier rows"),
                    key="outlier_radio"
                )

                if st.button("Apply Outlier Fix"):
                    if outlier_action == "Drop outlier rows":
                        st.session_state['current_data'] = df[
                            (df[outlier_col] >= lower_bound) & (df[outlier_col] <= upper_bound)]
                        st.success("Outliers dropped! Refreshing...")
                        st.rerun()
                    elif outlier_action == "Cap outliers (Baskılama)":
                        # Uç değerleri alt ve üst sınırlara eşitliyoruz
                        df[outlier_col] = np.where(df[outlier_col] < lower_bound, lower_bound, df[outlier_col])
                        df[outlier_col] = np.where(df[outlier_col] > upper_bound, upper_bound, df[outlier_col])
                        st.session_state['current_data'] = df
                        st.success("Outliers capped! Refreshing...")
                        st.rerun()
            else:
                st.success(f"✨ No outliers in '{outlier_col}'.")
        else:
            st.info("No numeric columns to check.")


# --- 3. Yan Menü (Sidebar) Filtreleme ---
def sidebar_filtering():
    df = st.session_state['current_data']
    st.sidebar.header("🎯 Advanced Filtering")
    st.sidebar.write("Filter your data dynamically:")

    # tolist() elde ettiğimiz pandas indexi python listesine çevirdi
    numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

    # sayısal sütun yoksa filtreme menüsünü hiç göstermemesi için ife soktuk.
    if numeric_columns:
        filter_column = st.sidebar.selectbox("Select column to filter by:", numeric_columns)

        min_val = float(df[filter_column].min())
        max_val = float(df[filter_column].max())

        if min_val < max_val:
            selected_range = st.sidebar.slider(
                f"Select range for {filter_column}:",
                min_val, max_val, (min_val, max_val)
            )

            df_filtered = df[(df[filter_column] >= selected_range[0]) & (df[filter_column] <= selected_range[1])]
            st.sidebar.success(f"Data filtered! Showing {df_filtered.shape[0]} rows.")
            return df_filtered
        else:
            st.sidebar.info("Selected column has only one unique value.")
            return df
    return df


# --- 4. Veri Dışa Aktarma Modülü ---
def export_data(df):
    st.divider()
    st.write("You can download the current (filtered & cleaned) dataset using the buttons below:")

    # butonları yanyana koyduk.
    dl_col1, dl_col2 = st.columns(2)

    with dl_col1:
        csv = df.to_csv(index=False).encode('utf-8')
        st.download_button(label="💾 Download as CSV", data=csv, file_name="cleaned_data.csv", mime="text/csv")

    with dl_col2:
        # dosyayı ramde tutmak için.
        buffer = io.BytesIO()
        # hazırlanacak exceli buffera yazmak için
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Cleaned_Data')
        st.download_button(label="📊 Download as Excel", data=buffer.getvalue(), file_name="cleaned_data.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# --- 5. Görselleştirme Modülü ---
def visualization_module(df):
    st.divider()
    st.subheader("📈 Interactive Data Visualization")

    columns = df.columns.tolist()

    col1, col2, col3 = st.columns(3)

    with col1:
        x_axis = st.selectbox("Select X-axis:", columns)
    with col2:
        y_axis = st.selectbox("Select Y-axis:", columns)
    with col3:
        # DEĞİŞİKLİK: selectbox yerine multiselect kullanıldı.
        # Kullanıcı birden fazla grafik seçip aynı anda karşılaştırabilecek.
        chart_types = st.multiselect("Select Chart Type(s) for Comparison:",
                                     ["Line Chart", "Bar Chart", "Scatter Plot",
                                      "Area Chart", "Pie Chart", "Box Plot", "Histogram", "Correlation Heatmap",
                                      "Scatter Matrix", "Parallel Coordinates"],
                                     default=["Line Chart"])  # Boş kalmaması için varsayılan atandı

    if df.empty:
        st.error("No data available to plot based on the current filter!")
        return

    if not chart_types:
        st.info("💡 Please select at least one chart type from the menu to visualize data.")
        return

    # DEĞİŞİKLİK: Seçilen her bir grafik için döngüye giriyoruz.
    for chart_type in chart_types:
        st.markdown(f"### 📊 {chart_type}")  # Grafikler arasına belirgin başlıklar atıyoruz

        # Hata Yönetimi 1: Y ekseni sayısal olmak zorunda olan grafikler için spesifik kontrol
        needs_numeric_y = chart_type not in ["Correlation Heatmap", "Histogram", "Box Plot", "Scatter Matrix",
                                             "Parallel Coordinates"]
        if needs_numeric_y and not pd.api.types.is_numeric_dtype(df[y_axis]):
            st.warning(f"⚠️ Cannot plot {chart_type} because the selected Y-axis ({y_axis}) is not numeric.")
            continue  # Bu grafiği atla, döngüdeki diğer grafiğe geç

        # Hata Yönetimi 2: Eksik veri kontrolü (Genel eksen gerektirmeyen grafikler hariç)
        needs_clean_axes = chart_type not in ["Histogram", "Correlation Heatmap", "Scatter Matrix",
                                              "Parallel Coordinates"]
        if needs_clean_axes and (df[x_axis].isnull().any() or df[y_axis].isnull().any()):
            st.warning(f"⚠️ There are missing values in the selected axes for {chart_type}. Please clean the data.")
            continue

        try:
            # Plotly grafikleri çizdiriliyor
            if chart_type == "Line Chart":
                fig = px.line(df, x=x_axis, y=y_axis, title=f"{y_axis} over {x_axis}", markers=True)
                st.plotly_chart(fig, use_container_width=True)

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

            elif chart_type == "Correlation Heatmap":
                numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
                if len(numeric_columns) > 1:
                    corr_matrix = df[numeric_columns].corr()
                    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Need at least two numeric columns to generate a correlation heatmap.")

            elif chart_type == "Scatter Matrix":
                numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
                if len(numeric_columns) > 1:
                    fig = px.scatter_matrix(df, dimensions=numeric_columns, title="Scatter Matrix")
                    fig.update_traces(diagonal_visible=False)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Need at least two numeric columns to generate a Scatter Matrix.")

            elif chart_type == "Parallel Coordinates":
                numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
                if len(numeric_columns) > 1:
                    fig = px.parallel_coordinates(df, dimensions=numeric_columns,
                                                  color=numeric_columns[0],
                                                  color_continuous_scale=px.colors.diverging.Tealrose)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Need at least two numeric columns to generate Parallel Coordinates.")
        except Exception as e:
            st.error(f"An error occurred while generating {chart_type}: {e}")




# --- 6. Makine Öğrenmesi Modülü
def machine_learning_module(df):
    st.divider()
    st.subheader(" Machine Learning: Predictive Analytics & Clustering")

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
                        X = df[feature_cols].copy()

                        if X.isnull().any().any():
                            st.error(
                                "⚠️ Data contains missing values. Please clean it from the 'Data Cleaning Tool' first.")
                            return

                        # Kategorik verileri sayıya çevir
                        X = pd.get_dummies(X, drop_first=True)

                        # K-Means mesafelere duyarlı olduğu için veriyi standardize etmek (ölçeklendirmek) gerek
                        scaler = StandardScaler()
                        X_scaled = scaler.fit_transform(X)

                        # Modeli Eğit
                        kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init='auto')
                        clusters = kmeans.fit_predict(X_scaled)

                        # Kümeleri orijinal veriye ekle
                        df_result = df.copy()
                        # Görselleştirmede ayrık renkler kullanması için sayıları string'e çeviriyoruz ("1", "2" gibi)
                        df_result['Cluster'] = clusters.astype(str)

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
                target_col = st.selectbox("Select Target Variable (Y) to predict:", all_columns)
            with ml_col2:
                feature_options = [col for col in all_columns if col != target_col]
                feature_cols = st.multiselect("Select Feature Variables (X):", feature_options,
                                              default=feature_options)

            if st.button("Train Model"):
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

                        # 2. X içindeki kategorik (metin) değişkenleri sayılara çevir (One-Hot Encoding)
                        X = pd.get_dummies(X, drop_first=True)

                        # --- REGRESYON ---
                        if task_type.startswith("Regression"):
                            if not pd.api.types.is_numeric_dtype(y):
                                st.error(
                                    "⚠️ For Regression, the Target Variable (Y) MUST be numeric. Please change the target or select Classification.")
                                return

                            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                            model = LinearRegression()
                            model.fit(X_train, y_train)
                            y_pred = model.predict(X_test)

                            r2 = r2_score(y_test, y_pred)
                            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

                            st.success("✅ Regression Model trained successfully!")
                            res_col1, res_col2 = st.columns(2)
                            res_col1.metric("R² Score (Accuracy)", f"{r2:.4f}")
                            res_col2.metric("RMSE (Error)", f"{rmse:.4f}")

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

                            # Sınıflandırma için Random Forest kullanıyoruz
                            model = RandomForestClassifier(random_state=42)
                            model.fit(X_train, y_train)
                            y_pred = model.predict(X_test)

                            acc = accuracy_score(y_test, y_pred)

                            st.success("✅ Classification Model trained successfully!")
                            st.metric("Accuracy Score", f"{acc:.4f}")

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

                # Sadece istatistiksel özetleri ve sütun isimlerini alıyoruz
                data_summary = df.describe().to_string()
                missing_values = df.isnull().sum().to_string()
                columns_list = df.columns.tolist()

                # LLM için Prompt Mühendisliği
                prompt = f"""
                You are an expert data analyst. I will provide you with the statistical summary of a dataset. 
                Do not write code. Just provide meaningful, business-oriented insights.

                Dataset Columns: {columns_list}

                Missing Values Overview:
                {missing_values}

                Statistical Summary:
                {data_summary}

                Based on the data above, please provide:
                1. A brief overview of the dataset's general characteristics.
                2. 3 bullet points highlighting the most interesting trends, correlations, or anomalies visible in the summary.
                3. A quick recommendation on what the user should investigate further.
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
    st.subheader("📈 Time Series Forecasting (ARIMA)")
    st.write("Predict future values based on historical time-stamped or sequential data.")

    # Zaman ve hedef sütunları için seçim
    all_cols = df.columns.tolist()
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

    if len(numeric_cols) > 0:
        ts_col1, ts_col2 = st.columns(2)
        with ts_col1:
            time_col = st.selectbox("Select Time/Sequence Column (X-Axis):", all_cols)
        with ts_col2:
            target_col = st.selectbox("Select Target Variable to Forecast (Y-Axis):", numeric_cols)

        # Geleceğe dönük kaç adım tahmin edileceğini seçtiren slider
        forecast_steps = st.slider("How many future steps to forecast?", min_value=1, max_value=50, value=10)

        if st.button("Generate Forecast"):
            try:
                # Veriyi izole et ve NaN değerleri temizle
                ts_data = df[[time_col, target_col]].dropna()
                y = ts_data[target_col].values

                if len(y) < 10:
                    st.error("⚠️ Not enough data points. ARIMA needs more historical data to make a reliable forecast.")
                    return

                with st.spinner(" Training ARIMA model... This might take a few seconds."):
                    # ARIMA modelini kur ve eğit (order=(5,1,0) genelde stabil çalışan bir başlangıç ayarıdır)
                    model = ARIMA(y, order=(5, 1, 0))
                    model_fit = model.fit()

                    # Geleceği tahmin et
                    forecast = model_fit.forecast(steps=forecast_steps)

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
                        title=f"ARIMA Forecast for {target_col}",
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
        df = st.session_state['current_data']# En tepeye Dashboard kartlarını ekleyelim (Opsiyonel ama şık durur)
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

# Bu satır main fonksiyonunun TAMAMEN DIŞINDA, en solda olmalı
if __name__ == "__main__":
    main()
