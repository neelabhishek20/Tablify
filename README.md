# Tablify – Data Cleaning & Analysis Platform

**Tablify** is a Python-based data analysis platform built with Streamlit that simplifies data cleaning, exploratory data analysis, anomaly detection, dataset comparison, and report generation through an interactive interface.

## 🚀 Live Demo

[**Try Tablify Here**](https://tablify-data-analyzer.streamlit.app/)

## ✨ Features

- **Dataset Overview:** Get a quick overview of uploaded datasets, including dimensions, columns, and data types.
- **Data Cleaning:** Identify and handle missing values and duplicate records.
- **Exploratory Data Analysis (EDA):** Generate statistical summaries and visualizations to understand your data.
- **Anomaly Detection:** Identify unusual data points using machine learning techniques.
- **Data Profiling:** Generate detailed insights into dataset quality and structure.
- **Advanced Insights:** Explore additional patterns and insights from your data.
- **Dataset Comparison:** Compare two datasets to identify added, removed, modified, and unchanged records, along with schema and statistical differences.
- **PDF Reports:** Generate downloadable reports containing analysis results.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and anomaly detection |
| Plotly | Interactive visualizations |
| Matplotlib & Seaborn | Data visualization |
| ReportLab | PDF report generation |

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/neelabhishek20/Tablify.git
```

### 2. Navigate to the project directory

```bash
cd Tablify
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app_test.py
```

The application will open in your browser at the local Streamlit address.

## 📁 Project Structure

```text
Tablify/
│
├── app.py
├── app_test.py
├── requirements.txt
├── README.md
│
├── src/
│   └── [Project modules]
│
└── tests/
    └── [Test files]
```

## 🌐 Deployment

Tablify is deployed using **Streamlit Community Cloud**.

Live application: https://tablify-data-analyzer.streamlit.app/

## 🎯 Project Objective

The objective of Tablify is to make data analysis more accessible by bringing essential data preparation, exploration, anomaly detection, comparison, and reporting capabilities together in one platform.

## 👨‍💻 Author

**Neel Abhishek**

GitHub: [@neelabhishek20](https://github.com/neelabhishek20)

---

If you find Tablify useful, consider giving the repository a ⭐ on GitHub!
