# 📊 Smart Data Assistant: No-Code Analytics & AI Platform

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Framework-FF4B4B.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E.svg)
![Gemini API](https://img.shields.io/badge/Google_Gemini-AI_Integration-00A89A.svg)

## 🚀 Overview
**Smart Data Assistant** is a comprehensive, no-code data analysis and visualization platform designed to bridge the gap between complex statistical modeling and non-technical users. Built as a graduation thesis project, it empowers professionals to ingest, clean, visualize, and apply predictive machine learning models to their datasets through an intuitive graphical interface—without writing a single line of code.

## ✨ Key Features
* **📂 Dynamic Data Ingestion:** Seamlessly upload and process `.csv` and `.xlsx` files with automated format sanitization.
* **🧹 Automated Data Cleaning:** Built-in exploratory data analysis (EDA) and automated outlier detection/capping using the **Interquartile Range (IQR)** method.
* **🤖 Predictive Machine Learning:** Train and evaluate models instantly. Supports **Regression**, **Classification**, and **K-Means Clustering** algorithms.
* **📈 Time Series Forecasting:** Integrated **ARIMA** statistical modeling for predicting future sequential trends based on historical data.
* **🧠 AI-Powered Insights:** Integrated with the **Google Gemini API** to act as a virtual data analyst, automatically generating text-based insights, anomaly detections, and business recommendations from statistical summaries.
* **📊 Interactive Visualization:** Generate dynamic, filterable, and responsive charts to uncover hidden data patterns.

## 🛠️ Tech Stack
* **Frontend/UI:** Streamlit
* **Data Engineering:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn
* **Statistical Modeling:** Statsmodels (ARIMA)
* **Data Visualization:** Plotly, Streamlit Native Charts
* **Generative AI:** Google Generative AI (Gemini Flash)

## 📸 Screenshots
*(Note: You can add your project screenshots here to show the UI)*
## 💻 Installation & Local Setup
To run this project locally on your machine, follow these steps:

1. **Clone the repository:**
  
   git clone [https://github.com/ahmetmuhtar46/Smart-Data-Assistant.git](https://github.com/ahmetmuhtar46/Smart-Data-Assistant.git)
   cd Smart-Data-Assistant

2. Install the required dependencies:

pip install -r requirements.txt

3.
Configure API Keys:
Create a .streamlit/secrets.toml file in the root directory and add your Google Gemini API key:

Ini, TOML
GEMINI_API_KEY = "your_api_key_here"

4.Run the application:


streamlit run app.py