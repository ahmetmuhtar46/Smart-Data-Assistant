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

st.set_page_config(page_title="Smart Data Assistant", layout="wide")

st.title("📊 Data Analysis and Visualization Platform")
st.write("Welcome! Please upload your dataset to begin analysis.")

# File uploader
uploaded_file = st.file_uploader("Choose a data file", type=["csv", "xlsx"]) # sadece csv ve xlsx istediğimiz için typeda onları belirterek fonksiyonu kısıtladık.
                                                                              # ilerde  accept_multiple_files eklenebilir buraya
if uploaded_file is not None:
    st.success("File successfully uploaded!")

    try:
        # Read the file
        if uploaded_file.name.endswith('.csv'):
            df = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(uploaded_file)

        # Clean hidden newlines in column names
        df.columns = df.columns.str.replace('\n', ' ', regex=False)

        st.subheader("🔍 Data Exploration")

        tab1, tab2, tab3 = st.tabs(["Data Preview", "Data Summary", "Missing Values"])

        with tab1:
            st.dataframe(df.head(), use_container_width=False) # tabloyu uzunluğunu kısa tutmak için use_container_width=False kullanıldı.
            st.write(f"**Dataset Shape:** {df.shape[0]} rows and {df.shape[1]} columns.") # df.shape metodu her zaman verinin (satır_sayısı,sütun_sayısı) şeklinde verir.
                                                                                          # o yüzden df.shape[0] ve df.shape[1] olarak kullanıldı.
        with tab2:
            st.write("Descriptive statistics for numeric columns:")
            st.dataframe(df.describe(), use_container_width=False) # df describe bütün sayısal süünlar için ortalam değerleri vs hesaplar.

        with tab3:
            st.write("Number of missing values per column:")
            st.dataframe(df.isnull().sum(), use_container_width=False)

        st.divider()

        # --- DATA CLEANING SECTION ---
        st.subheader("🛠️ Data Cleaning Tool")

        if df.isnull().sum().sum() > 0:
            st.warning("⚠️ Missing values detected! It is recommended to clean them.")

            clean_option = st.radio(
                "How would you like to handle missing values?",
                ("Do nothing (Keep as is)",
                 "Drop rows with missing values",
                 "Fill missing values (Mean for numbers, Mode for text)")
            )

            if clean_option == "Drop rows with missing values":
                df = df.dropna() # satırda tek bir boşluk varsa bile bütün satırı silen metod dropna()
                st.success("Rows with missing values successfully dropped!")
            elif clean_option == "Fill missing values (Mean for numbers, Mode for text)":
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

                st.success("Missing values successfully filled! (Numeric ➔ Mean, Text ➔ Mode)")
        else:
            st.success("✨ Great! Your dataset has no missing values.")

        st.divider()

        # --- YAN MENÜ (SIDEBAR) VE FİLTRELEME ---
        st.sidebar.header("🎯 Advanced Filtering")
        st.sidebar.write("Filter your data dynamically:")

        numeric_columns = df.select_dtypes(include=np.number).columns.tolist()  # tolist() elde ettiğimiz pandas indexi python
                                                                                 # listesine çevirdi

        if numeric_columns: # sayısal sütun yoksa filtreme menüsünü hiç göstermemesi için ife soktuk.
            filter_column = st.sidebar.selectbox("Select column to filter by:", numeric_columns)

            min_val = float(df[filter_column].min())
            max_val = float(df[filter_column].max())

            if min_val < max_val:
                selected_range = st.sidebar.slider(
                    f"Select range for {filter_column}:",
                    min_val, max_val, (min_val, max_val)
                )

                df = df[(df[filter_column] >= selected_range[0]) & (df[filter_column] <= selected_range[1])]
                st.sidebar.success(f"Data filtered! Showing {df.shape[0]} rows.")
            else:
                st.sidebar.info("Selected column has only one unique value.")

        # --- EXPORT SECTION ---
        st.write("You can download the current (filtered & cleaned) dataset using the buttons below:")

        dl_col1, dl_col2 = st.columns(2) # butonları yanyana koyduk.

        with dl_col1:
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(label="💾 Download as CSV", data=csv, file_name="cleaned_data.csv", mime="text/csv")

        with dl_col2:
            buffer = io.BytesIO() #dosyayı ramde tutmak için.
            with pd.ExcelWriter(buffer, engine='openpyxl') as writer: # hazırlanacak exceli buffera yazmak için
                df.to_excel(writer, index=False, sheet_name='Cleaned_Data')
            st.download_button(label="📊 Download as Excel", data=buffer.getvalue(), file_name="cleaned_data.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

        st.divider()

        # --- VISUALIZATION SECTION (GELİŞTİRİLMİŞ) ---
        st.subheader("📈 Interactive Data Visualization")

        columns = df.columns.tolist()

        col1, col2, col3 = st.columns(3)

        with col1:
            x_axis = st.selectbox("Select X-axis:", columns)
        with col2:
            y_axis = st.selectbox("Select Y-axis:", columns)
        with col3:
            # YENİ GRAFİK TÜRLERİ EKLENDİ
            chart_type = st.selectbox("Select Chart Type:",
                                      ["Line Chart", "Bar Chart", "Scatter Plot",
                                       "Area Chart", "Pie Chart", "Box Plot", "Histogram", "Correlation Heatmap",
                                       "Scatter Matrix", "Parallel Coordinates"])

        # Histogram grafiği Y eksenine ihtiyaç duymadan sadece X'in frekansını ölçebildiği için onu uyarıdan muaf tuttuk
        # Mevcut kodundaki if bloğunu şu şekilde güncelle:
        if not pd.api.types.is_numeric_dtype(df[y_axis]) and chart_type not in ["Correlation Heatmap", "Histogram",
                                                                                "Box Plot", "Scatter Matrix",
                                                                                "Parallel Coordinates"]:
            st.warning(f"⚠️ Warning: The selected Y-axis ({y_axis}) is not numeric.")

        if df.empty:
            st.error("No data available to plot based on the current filter!")
        elif df[x_axis].isnull().any() or (
                df[y_axis].isnull().any() and chart_type not in ["Histogram", "Correlation Heatmap"]):
            st.error("There are missing values in the selected axes. Please clean the data.")
        else:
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
                # Histogram genelde tek değişkenin dağılımını gösterir, X ekseni baz alınır
                fig = px.histogram(df, x=x_axis, title=f"Histogram Distribution of {x_axis}")
                st.plotly_chart(fig, use_container_width=True)

            elif chart_type == "Correlation Heatmap":
                st.markdown("**Correlation Heatmap** showing relationships between numerical columns:")
                if len(numeric_columns) > 1:
                    corr_matrix = df[numeric_columns].corr()
                    fig = px.imshow(corr_matrix, text_auto=True, aspect="auto", color_continuous_scale="RdBu_r")
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Need at least two numeric columns to generate a correlation heatmap.")
            elif chart_type == "Scatter Matrix":
                st.markdown("**Scatter Matrix (Pair Plot)** showing relationships across numeric columns:")
                if len(numeric_columns) > 1:
                    fig = px.scatter_matrix(df, dimensions=numeric_columns, title="Scatter Matrix")
                    fig.update_traces(diagonal_visible=False)  # Çapraz eksendeki gereksiz yoğunluğu gizler
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Need at least two numeric columns to generate a Scatter Matrix.")

            elif chart_type == "Parallel Coordinates":
                st.markdown("**Parallel Coordinates Plot** for multidimensional numerical data:")
                if len(numeric_columns) > 1:
                    # Renklendirme için ilk sayısal kolonu referans alıyoruz
                    fig = px.parallel_coordinates(df, dimensions=numeric_columns,
                                                  color=numeric_columns[0],
                                                  color_continuous_scale=px.colors.diverging.Tealrose)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Need at least two numeric columns to generate Parallel Coordinates.")
        # --- MACHINE LEARNING SECTION ---
        st.divider()
        st.subheader("🤖 Machine Learning: Predictive Analytics")

        # Regresyon modeli için şimdilik sadece sayısal verileri kullanıyoruz
        ml_numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

        if len(ml_numeric_cols) > 1:
            st.write("Train a Linear Regression model to predict a target variable.")

            ml_col1, ml_col2 = st.columns(2)
            with ml_col1:
                target_col = st.selectbox("Select Target Variable (Y) to predict:", ml_numeric_cols)
            with ml_col2:
                # Hedef değişkenin kendisini özellikler (X) listesinden çıkarıyoruz
                feature_options = [col for col in ml_numeric_cols if col != target_col]
                feature_cols = st.multiselect("Select Feature Variables (X):", feature_options,
                                              default=feature_options)

            if st.button("Train Model"):
                if not feature_cols:
                    st.warning("⚠️ Please select at least one feature variable.")
                else:
                    try:
                        # 1. Veriyi X ve Y olarak ayır
                        X = df[feature_cols]
                        y = df[target_col]

                        # 2. Veriyi Eğitim (%80) ve Test (%20) olarak böl
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                        # 3. Modeli tanımla ve eğit
                        model = LinearRegression()
                        model.fit(X_train, y_train)

                        # 4. Test verisi üzerinde tahmin yap
                        y_pred = model.predict(X_test)

                        # 5. Başarı metriklerini hesapla
                        r2 = r2_score(y_test, y_pred)
                        rmse = np.sqrt(mean_squared_error(y_test, y_pred))

                        st.success("✅ Model trained successfully!")

                        # Sonuçları ekrana bas
                        res_col1, res_col2 = st.columns(2)
                        res_col1.metric("R² Score (Accuracy)", f"{r2:.4f}")
                        res_col2.metric("RMSE (Error)", f"{rmse:.4f}")

                        st.info("""
                        💡 **How to interpret these results?**
                        - **R² Score:** Varies between 0 and 1. Closer to 1 means the model explains the variance well (higher accuracy).
                        - **RMSE:** Root Mean Squared Error. Shows the average distance between predicted and actual values. Lower is better.
                        """)
                    except Exception as e:
                        st.error(f"An error occurred during model training: {e}")
        else:
            st.warning("Not enough numeric columns to train a Machine Learning model. Need at least 2.")

        # --- AI-POWERED INSIGHTS SECTION ---
        st.divider()
        st.subheader("🧠 AI-Powered Data Interpretation")
        st.write("Let the Smart Assistant analyze your data summary and generate text-based insights.")


        API_KEY = st.secrets["GEMINI_API_KEY"]


        if st.button("Generate Insights with AI"):
            with st.spinner("🤖 AI is analyzing your data... Please wait."):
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

        # --- DIMENSIONALITY REDUCTION (PCA) SECTION ---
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
                st.warning(
                    "⚠️ Please select at least 3 numerical columns to see the benefit of dimensionality reduction.")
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
    except Exception as e:
        st.error(f"An error occurred: {e}")
