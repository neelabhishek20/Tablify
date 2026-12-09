import json
import hashlib
from io import BytesIO

import pandas as pd
import plotly.express as px
import streamlit as st

from src.cleaning.data_cleaner import clean_dataset
from src.analysis.data_profiler import profile_dataset
from src.analysis.eda import generate_eda_report
from src.analysis.advanced_insights import generate_advanced_insights
from src.ml.anomaly_detector import detect_anomalies
from src.reports.pdf_report import generate_pdf_report, generate_comparison_pdf


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Tablify | Data Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS — DARK Tablify DESIGN SYSTEM
# ============================================================

st.markdown("""
<style>

/* BUTTON STYLING */
.stButton > button,
.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid #477cc6;
    background: linear-gradient(110deg, #347fe3, #665fd1);
    color: white;
    font-weight: 700;
    padding: 0.55rem 1rem;
    transition: all 0.15s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    border-color: #83b4ff;
    box-shadow: 0 7px 20px rgba(53, 117, 215, 0.24);
    color: white;
}

/* INPUT FIELDS */
.stTextInput input,
.stNumberInput input,
.stSelectbox [data-baseweb="select"],
.stMultiSelect [data-baseweb="select"],
.stTextArea textarea {
    background: #111d30;
    border-color: #314563;
    color: #edf3ff;
}

/* INPUT FOCUS */
.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus {
    border-color: #477cc6;
    box-shadow: 0 0 0 1px #477cc6;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    border: 1px solid #314563;
    border-radius: 10px;
}

/* METRICS */
[data-testid="stMetric"] {
    background: #111d30;
    border: 1px solid #314563;
    padding: 15px;
    border-radius: 10px;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #0b1424;
}

/* HEADINGS */
h1, h2, h3 {
    color: #edf3ff;
}

/* GENERAL TEXT */
p, label, span {
    color: #d5deed;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def read_upload(file):
    """Read CSV or Excel files uploaded through Streamlit."""

    if file is None:
        return None

    raw = file.getvalue()

    if file.name.lower().endswith(".csv"):
        try:
            return pd.read_csv(BytesIO(raw))
        except UnicodeDecodeError:
            return pd.read_csv(
                BytesIO(raw),
                encoding="latin-1"
            )

    if file.name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(raw))

    raise ValueError("Please upload a CSV or Excel file.")


def file_signature(file):
    """Generate a content-based file signature."""

    return hashlib.sha256(file.getvalue()).hexdigest()


def safe_equal(a, b):
    """Safely compare two values, including missing values."""

    try:
        if pd.isna(a) and pd.isna(b):
            return True
    except (TypeError, ValueError):
        pass

    try:
        result = a == b
        return bool(result)
    except (TypeError, ValueError):
        return False


def percentage_change(old, new):
    """Calculate percentage change safely."""

    if old == 0:
        return None

    return round(((new - old) / abs(old)) * 100, 2)


def compare_data(a, b, key):
    """Compare two datasets using a unique identifier column."""

    if key not in a.columns or key not in b.columns:
        raise ValueError(
            "The matching column must exist in both datasets."
        )

    if a[key].isna().any() or b[key].isna().any():
        raise ValueError(
            "The matching column contains missing values."
        )

    if a[key].duplicated().any() or b[key].duplicated().any():
        raise ValueError(
            "The matching column must contain unique values in both datasets."
        )

    # Normalize IDs to strings for matching across compatible dtype changes.
    a_work = a.copy()
    b_work = b.copy()

    a_work[key] = a_work[key].astype(str)
    b_work[key] = b_work[key].astype(str)

    if a_work[key].duplicated().any() or b_work[key].duplicated().any():
        raise ValueError(
            "The matching column contains IDs that become duplicates "
            "when converted to text. Use a consistent ID format in both datasets."
        )

    a_ids = set(a_work[key])
    b_ids = set(b_work[key])

    added_ids = b_ids - a_ids
    removed_ids = a_ids - b_ids
    common_ids = a_ids & b_ids

    added = b_work[b_work[key].isin(added_ids)].copy()
    removed = a_work[a_work[key].isin(removed_ids)].copy()

    common_columns = [
        c for c in a.columns if c in b.columns
    ]

    compare_columns = [
        c for c in common_columns if c != key
    ]

    ai = a_work.set_index(key)
    bi = b_work.set_index(key)

    changed_rows = []

    changed_cells = []

    for record_id in sorted(common_ids):

        row_changes = {key: record_id}

        for column in compare_columns:

            value_a = ai.at[record_id, column]
            value_b = bi.at[record_id, column]

            if not safe_equal(value_a, value_b):

                row_changes[f"{column} (A)"] = value_a
                row_changes[f"{column} (B)"] = value_b

                changed_cells.append({
                    key: record_id,
                    "Column": column,
                    "Dataset A": value_a,
                    "Dataset B": value_b,
                })

        if len(row_changes) > 1:
            changed_rows.append(row_changes)

    # ========================================================
    # SCHEMA COMPARISON
    # ========================================================

    added_columns = [
        c for c in b.columns if c not in a.columns
    ]

    removed_columns = [
        c for c in a.columns if c not in b.columns
    ]

    dtype_changes = []

    for column in common_columns:

        dtype_a = str(a[column].dtype)
        dtype_b = str(b[column].dtype)

        if dtype_a != dtype_b:

            dtype_changes.append({
                "Column": column,
                "Dataset A Type": dtype_a,
                "Dataset B Type": dtype_b,
            })

    # ========================================================
    # NUMERICAL STATISTICS COMPARISON
    # Exclude Boolean columns to prevent Boolean subtraction.
    # ========================================================

    numerical_comparison = []

    numeric_columns = [
        c for c in common_columns
        if pd.api.types.is_numeric_dtype(a[c])
        and pd.api.types.is_numeric_dtype(b[c])
        and not pd.api.types.is_bool_dtype(a[c])
        and not pd.api.types.is_bool_dtype(b[c])
    ]

    for column in numeric_columns:

        for label, series_a, series_b in [
            ("Mean", a[column].mean(), b[column].mean()),
            ("Median", a[column].median(), b[column].median()),
            ("Minimum", a[column].min(), b[column].min()),
            ("Maximum", a[column].max(), b[column].max()),
            ("Standard deviation", a[column].std(), b[column].std()),
        ]:

            change = None

            if (
                pd.notna(series_a)
                and pd.notna(series_b)
                and series_a != 0
            ):
                change = round(
                    ((series_b - series_a) / abs(series_a)) * 100,
                    2
                )

            numerical_comparison.append({
                "Column": column,
                "Statistic": label,
                "Dataset A": series_a,
                "Dataset B": series_b,
                "Change (%)": change,
            })

    # ========================================================
    # CATEGORICAL DISTRIBUTION COMPARISON
    # Include Boolean columns as categorical data.
    # ========================================================

    categorical_comparison = []

    categorical_columns = [
        c for c in common_columns
        if (
            pd.api.types.is_object_dtype(a[c])
            or isinstance(a[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(a[c])
            or pd.api.types.is_bool_dtype(a[c])
        )
        and (
            pd.api.types.is_object_dtype(b[c])
            or isinstance(b[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(b[c])
            or pd.api.types.is_bool_dtype(b[c])
        )
    ]

    for column in categorical_columns:

        counts_a = (
            a[column]
            .fillna("<MISSING>")
            .astype(str)
            .value_counts()
        )

        counts_b = (
            b[column]
            .fillna("<MISSING>")
            .astype(str)
            .value_counts()
        )

        for category in sorted(
            set(counts_a.index) | set(counts_b.index)
        ):

            count_a = int(counts_a.get(category, 0))
            count_b = int(counts_b.get(category, 0))

            categorical_comparison.append({
                "Column": column,
                "Category": category,
                "Dataset A": count_a,
                "Dataset B": count_b,
                "Difference": count_b - count_a,
            })

    return {
        "added": added,
        "removed": removed,
        "changed": pd.DataFrame(changed_rows),
        "changed_cells": pd.DataFrame(changed_cells),
        "shared": len(common_ids),
        "added_columns": added_columns,
        "removed_columns": removed_columns,
        "dtype_changes": pd.DataFrame(dtype_changes),
        "numerical_comparison": pd.DataFrame(numerical_comparison),
        "categorical_comparison": pd.DataFrame(categorical_comparison),
        "missing_a": int(a.isna().sum().sum()),
        "missing_b": int(b.isna().sum().sum()),
        "duplicates_a": int(a.duplicated().sum()),
        "duplicates_b": int(b.duplicated().sum()),
        "rows_a": len(a),
        "rows_b": len(b),
        "columns_a": len(a.columns),
        "columns_b": len(b.columns),
    }


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

PAGE_OPTIONS = [
    "Dataset Overview",
    "Data Cleaning",
    "Exploratory Data Analysis",
    "Anomaly Detection",
    "Data Profile",
    "Advanced Insights",
    "Dataset Comparison",
]

PAGE_ICONS = {
    "Dataset Overview": "🏠",
    "Data Cleaning": "🧹",
    "Exploratory Data Analysis": "📈",
    "Anomaly Detection": "🛡️",
    "Data Profile": "🧾",
    "Advanced Insights": "💡",
    "Dataset Comparison": "🔄",
}

with st.sidebar:

    st.markdown(
        """
        <div class="brand-mark">
            <div class="brand-icon">▥</div>
            <div>
                <div class="brand-name">Tablify</div>
                <div class="brand-sub">DATA INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        PAGE_OPTIONS,
        format_func=lambda item: f"{PAGE_ICONS[item]}  {item}",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("**TABLIFY 3.2**")
    st.caption("Intelligent Data Analysis Workspace")
    st.caption("● Local session")

# ============================================================
# APPLICATION HEADER
# ============================================================

page_subtitles = {
    "Dataset Overview": "Understand your data at a glance.",
    "Data Cleaning": "Prepare reliable, analysis-ready data.",
    "Exploratory Data Analysis": "Discover patterns, trends and relationships.",
    "Anomaly Detection": "Identify unusual records and outliers.",
    "Data Profile": "Inspect structure, quality and distributions.",
    "Advanced Insights": "Turn analytical results into useful observations.",
    "Dataset Comparison": "Compare two dataset versions and understand what changed.",
}

st.markdown(
    f"""
    <div class="topbar">
        <div>
            <div class="topbar-title">{PAGE_ICONS[page]} {page}</div>
            <div class="topbar-subtitle">{page_subtitles[page]}</div>
        </div>
        <div class="status-pill">● WORKSPACE ACTIVE</div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

session_defaults = {
    "df": None,
    "original_df": None,
    "cleaned_df": None,
    "cleaning_report": None,
    "anomaly_df": None,
    "pdf_report": None,
    "comparison_result": None,
    "comparison_df_a": None,
    "comparison_df_b": None,
    "comparison_signature": None,
    "comparison_pdf_report": None,
}

for state_key, default_value in session_defaults.items():

    if state_key not in st.session_state:
        st.session_state[state_key] = default_value


# ============================================================
# MAIN DATASET UPLOAD
# ============================================================

# Dataset Comparison has its own two uploaders, so it must not depend
# on the primary dataset uploader.
if page != "Dataset Comparison":

    uploaded_file = st.sidebar.file_uploader(
        "Upload your primary dataset",
        type=["csv", "xlsx", "xls"],
        key="primary_dataset_uploader",
    )

    if uploaded_file is not None:

        current_file_signature = file_signature(uploaded_file)

        if st.session_state.get("primary_file_signature") != current_file_signature:

            try:
                loaded_df = read_upload(uploaded_file)

                if loaded_df is None or loaded_df.empty:
                    raise ValueError("The uploaded dataset is empty.")

                st.session_state["df"] = loaded_df.copy()
                st.session_state["original_df"] = loaded_df.copy()
                st.session_state["cleaned_df"] = None
                st.session_state["cleaning_report"] = None
                st.session_state["anomaly_df"] = None
                st.session_state["pdf_report"] = None
                st.session_state["primary_file_signature"] = current_file_signature

                st.success(
                    f"Loaded {uploaded_file.name} successfully."
                )

            except Exception as e:
                st.sidebar.error(f"Unable to load dataset: {e}")

df = st.session_state.get("df")

if page != "Dataset Comparison":

    if df is not None and not df.empty:

        st.sidebar.success(
            f"Primary dataset loaded: {len(df):,} rows × {len(df.columns)} columns"
        )

    else:

        st.sidebar.info(
            "Upload a primary dataset to use the analysis tools."
        )

        if df is None:
            st.info(
                "👋 Welcome to Tablify! Upload a CSV or Excel dataset "
                "using the uploader in the sidebar to get started."
            )
            st.stop()

        if df.empty:
            st.warning(
                "The uploaded dataset is empty. Please upload a dataset containing records."
            )
            st.stop()




# COMMON DATASET INFORMATION

if df is not None and not df.empty:

    profile = profile_dataset(df)

    rows = len(df)
    cols = len(df.columns)
    missing = int(df.isnull().sum().sum())
    duplicates = int(df.duplicated().sum())
    cells = df.size

    quality = (
        max(0, min(100, 100 * (1 - (missing + duplicates) / cells)))
        if cells else 100
    )

# ============================================================
# DATASET OVERVIEW
# ============================================================

if page == "Dataset Overview":

    st.markdown("""
    <div class="hero">
        <h1>Dataset Overview</h1>
        <p>Explore your dataset structure, quality and performance.</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("Total Rows", f"{rows:,}")

    with c2:
        metric_card("Total Columns", cols)

    with c3:
        metric_card("Missing Cells", missing)

    with c4:
        metric_card("Duplicate Rows", duplicates)

    st.markdown("### Dataset Quality")

    c1, c2 = st.columns([2, 1])

    with c1:
        st.progress(int(quality))
        st.write(f"Overall Data Quality: **{quality:.1f}%**")

    with c2:
        st.metric(
            "Memory Usage",
            f"{profile['memory_usage_mb']} MB"
        )

    st.markdown("### Dataset Preview")

    max_preview = min(100, rows)

    if max_preview <= 5:
        n = rows
        st.caption(f"Showing all {rows} rows.")

    else:
        n = st.slider(
            "Preview rows",
            min_value=5,
            max_value=max_preview,
            value=min(10, max_preview),
            key="preview_rows_slider"
        )

    st.dataframe(
        df.head(n),
        use_container_width=True
    )

    st.markdown("### Column Information")

    st.dataframe(
        pd.DataFrame(profile["columns"]).T,
        use_container_width=True
    )


# ============================================================
# DATA CLEANING
# ============================================================

elif page == "Data Cleaning":

    st.markdown("""
    <div class="hero">
        <h1>Data Cleaning</h1>
        <p>Remove duplicates and handle missing values to prepare your data.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Before Cleaning")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Missing Values", int(df.isnull().sum().sum()))
    c3.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.markdown("### Cleaning Options")

    missing_strategy = st.selectbox(
        "Missing Value Strategy",
        [
            "mean",
            "median",
            "mode",
            "drop",
        ],
        help="Choose how missing values should be handled."
    )

    remove_duplicates = st.checkbox(
        "Remove duplicate rows",
        value=True
    )

    if st.button(
        "🧹 Clean Dataset",
        type="primary",
        use_container_width=True
    ):

        try:

            cleaned_result = clean_dataset(df)

            if isinstance(cleaned_result, tuple):
                cleaned_df = cleaned_result[0]
                cleaning_report = (
                    cleaned_result[1]
                    if len(cleaned_result) > 1
                    else {}
                )

            else:
                cleaned_df = cleaned_result
                cleaning_report = {}

            if not isinstance(cleaned_df, pd.DataFrame):
                raise ValueError(
                    "The cleaning function did not return a DataFrame."
                )

            # Apply user-selected duplicate removal.
            if remove_duplicates:
                cleaned_df = cleaned_df.drop_duplicates()

            # Apply selected missing-value strategy.
            for column in cleaned_df.columns:

                if not cleaned_df[column].isnull().any():
                    continue

                if missing_strategy == "drop":
                    cleaned_df = cleaned_df.dropna(subset=[column])

                elif pd.api.types.is_numeric_dtype(cleaned_df[column]):

                    if missing_strategy == "mean":
                        cleaned_df[column] = cleaned_df[column].fillna(
                            cleaned_df[column].mean()
                        )

                    elif missing_strategy == "median":
                        cleaned_df[column] = cleaned_df[column].fillna(
                            cleaned_df[column].median()
                        )

                    elif missing_strategy == "mode":
                        mode_values = cleaned_df[column].mode()

                        if not mode_values.empty:
                            cleaned_df[column] = cleaned_df[column].fillna(
                                mode_values.iloc[0]
                            )

                else:

                    mode_values = cleaned_df[column].mode()

                    if not mode_values.empty:
                        cleaned_df[column] = cleaned_df[column].fillna(
                            mode_values.iloc[0]
                        )

            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["cleaning_report"] = cleaning_report

            st.success("Dataset cleaning completed successfully!")

        except Exception as e:
            st.error(f"Cleaning failed: {e}")

    cleaned_df = st.session_state.get("cleaned_df")

    if cleaned_df is not None:

        st.markdown("### Cleaning Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("Rows Before", f"{len(df):,}")
        c2.metric("Rows After", f"{len(cleaned_df):,}")
        c3.metric(
            "Rows Removed",
            f"{len(df) - len(cleaned_df):,}"
        )

        st.markdown("### Cleaned Dataset Preview")

        st.dataframe(
            cleaned_df.head(100),
            use_container_width=True
        )

        csv_data = cleaned_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇️ Download Cleaned Dataset",
            data=csv_data,
            file_name="tablify_cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True
        )


        try:
            # Handle missing values
            for column in cleaned_df.columns:

                if cleaned_df[column].isnull().sum() == 0:
                    continue

                if missing_strategy == "drop":

                    cleaned_df = cleaned_df.dropna(subset=[column])

                elif pd.api.types.is_numeric_dtype(cleaned_df[column]):

                    if missing_strategy == "mean":

                        cleaned_df[column] = cleaned_df[column].fillna(
                            cleaned_df[column].mean()
                        )

                    elif missing_strategy == "median":

                        cleaned_df[column] = cleaned_df[column].fillna(
                            cleaned_df[column].median()
                        )

                    elif missing_strategy == "mode":

                        mode_values = cleaned_df[column].mode()

                        if not mode_values.empty:
                            cleaned_df[column] = cleaned_df[column].fillna(
                                mode_values.iloc[0]
                            )

                else:

                    mode_values = cleaned_df[column].mode()

                    if not mode_values.empty:
                        cleaned_df[column] = cleaned_df[column].fillna(
                            mode_values.iloc[0]
                        )

            # Save cleaning results
            st.session_state["cleaned_df"] = cleaned_df
            st.session_state["cleaning_report"] = cleaning_report

            st.success("Dataset cleaning completed successfully!")

        except Exception as e:
            st.error(f"Cleaning failed: {e}")

    # Retrieve cleaned dataset
    cleaned_df = st.session_state.get("cleaned_df")

    if cleaned_df is not None:

        st.markdown("### Cleaning Results")

        c1, c2, c3 = st.columns(3)

        c1.metric("Rows Before", f"{len(df):,}")
        c2.metric("Rows After", f"{len(cleaned_df):,}")
        c3.metric(
            "Rows Removed",
            f"{len(df) - len(cleaned_df):,}"
        )

        st.markdown("### Cleaned Dataset Preview")

        st.dataframe(
            cleaned_df.head(100),
            use_container_width=True
        )

        csv_data = cleaned_df.to_csv(index=False).encode("utf-8")

        st.download_button(
    "⬇️ Download Cleaned Dataset",
    data=csv_data,
    file_name="tablify_cleaned_dataset.csv",
    mime="text/csv",
    key="download_cleaned_dataset",
    use_container_width=True
)
        # ============================================================
# EXPLORATORY DATA ANALYSIS
# ============================================================

elif page == "Exploratory Data Analysis":

    st.title("📈 Exploratory Data Analysis")

    try:

        report = generate_eda_report(df)

        st.markdown("### Numerical Summary")

        if report["numerical_summary"]:

            st.dataframe(
                pd.DataFrame(
                    report["numerical_summary"]
                ).T,
                use_container_width=True
            )

            nums = df.select_dtypes(
                include="number"
            ).columns.tolist()

            selected = st.selectbox(
                "Select numerical column",
                nums,
                key="eda_numeric_column"
            )

            fig = px.histogram(
                df,
                x=selected,
                title=f"Distribution of {selected}",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="eda_histogram"
            )

        else:
            st.info("No numerical columns found.")

        st.markdown("### Categorical Analysis")

        cats = list(report["categorical_summary"])

        if cats:

            selected_cat = st.selectbox(
                "Select categorical column",
                cats,
                key="eda_category_column"
            )

            counts = (
                df[selected_cat]
                .value_counts(dropna=False)
                .rename_axis("Category")
                .reset_index(name="Count")
            )

            fig = px.bar(
                counts,
                x="Category",
                y="Count",
                title=f"Distribution of {selected_cat}",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="eda_category_chart"
            )

        else:
            st.info("No categorical columns found.")

        st.markdown("### Correlation Analysis")

        if report["correlation"]:

            fig = px.imshow(
                pd.DataFrame(report["correlation"]),
                text_auto=True,
                color_continuous_scale="RdBu",
                title="Correlation Heatmap",
                template="plotly_dark"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="eda_correlation_heatmap"
            )

        else:
            st.info(
                "Not enough numerical columns for correlation analysis."
            )

    except Exception as e:
        st.error(f"Unable to generate EDA report: {e}")


# ============================================================
# ANOMALY DETECTION
# ============================================================

elif page == "Anomaly Detection":

    st.title("🎯 Anomaly Detection")

    st.write(
        "Identify unusual records in your numerical dataset using Isolation Forest."
    )

    if st.button(
        "Detect Anomalies",
        key="detect_anomalies_button"
    ):

        try:
            st.session_state["anomaly_df"] = detect_anomalies(df)
            st.session_state.pop("pdf_report", None)

        except Exception as e:
            st.error(f"Anomaly detection failed: {e}")

    if "anomaly_df" in st.session_state:

        result = st.session_state["anomaly_df"]

        if "is_anomaly" in result:

            count = int(result["is_anomaly"].sum())

            a, b, c = st.columns(3)

            with a:
                metric_card("Total Records", len(result))

            with b:
                metric_card("Normal Records", len(result) - count)

            with c:
                metric_card("Anomalies Found", count)

            st.markdown("### Detection Results")

            st.dataframe(
                result,
                use_container_width=True
            )

            if count:
                st.warning(
                    f"{count} potentially anomalous record(s) detected."
                )

            else:
                st.success("No anomalies detected.")

            st.download_button(
                "⬇️ Download Anomaly Results",
                result.to_csv(index=False).encode("utf-8"),
                "anomaly_results.csv",
                "text/csv",
                key="download_anomaly_results"
            )

        else:
            st.error(
                "The anomaly detector did not return an is_anomaly column."
            )
            # ============================================================
# DATA PROFILE
# ============================================================

elif page == "Data Profile":

    st.title("📋 Data Profile")

    st.write(
        "Get a detailed statistical and structural profile of your dataset."
    )

    profile = profile_dataset(df)

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("Total Rows", f"{profile['total_rows']:,}")

    with c2:
        metric_card("Total Columns", profile["total_columns"])

    with c3:
        metric_card("Total Cells", f"{profile['total_cells']:,}")

    with c4:
        metric_card(
            "Memory Usage",
            f"{profile['memory_usage_mb']} MB"
        )

    st.markdown("### Data Quality Summary")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "Missing Cells",
            f"{profile['missing_cells']:,}"
        )

    with c2:
        metric_card(
            "Missing Percentage",
            f"{profile['missing_percentage']}%"
        )

    with c3:
        metric_card(
            "Duplicate Rows",
            f"{profile['duplicate_rows']:,}"
        )

    st.markdown("### Column-Level Profile")

    columns = profile["columns"]

    if isinstance(columns, dict):
        column_df = pd.DataFrame(columns).T
    else:
        column_df = pd.DataFrame(columns)

    st.dataframe(
        column_df,
        use_container_width=True
    )

    st.markdown("### Missing Values by Column")

    missing_by_column = (
        df.isnull()
        .sum()
        .reset_index()
    )

    missing_by_column.columns = ["Column", "Missing Values"]

    missing_by_column = missing_by_column[
        missing_by_column["Missing Values"] > 0
    ]

    if not missing_by_column.empty:

        fig = px.bar(
            missing_by_column,
            x="Column",
            y="Missing Values",
            title="Missing Values Distribution",
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.success("No missing values found in the dataset.")

    st.markdown("### Data Types")

    dtype_df = (
        df.dtypes
        .astype(str)
        .value_counts()
        .reset_index()
    )

    dtype_df.columns = ["Data Type", "Column Count"]

    fig = px.pie(
        dtype_df,
        names="Data Type",
        values="Column Count",
        title="Column Data Type Distribution",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.markdown("### Data Types")

    dtype_df = (
        df.dtypes
        .astype(str)
        .value_counts()
        .reset_index()
    )

    dtype_df.columns = ["Data Type", "Column Count"]

    fig = px.pie(
        dtype_df,
        names="Data Type",
        values="Column Count",
        title="Column Data Type Distribution",
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="data_types_chart"
    )



# ============================================================
# ADVANCED INSIGHTS - VISUAL DASHBOARD
# ============================================================

elif page == "Advanced Insights":

    st.title("🧠 Advanced Data Insights")

    st.write(
        "Discover deeper patterns, statistical observations "
        "and potential data issues in your dataset."
    )

    try:

        insights = generate_advanced_insights(df)

        # ----------------------------------------------------
        # DATASET OVERVIEW
        # ----------------------------------------------------

        st.markdown("## 📊 Dataset Overview")

        total_rows = len(df)
        total_columns = len(df.columns)
        total_missing = int(df.isna().sum().sum())
        total_duplicates = int(df.duplicated().sum())

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        categorical_columns = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            metric_card("Total Records", f"{total_rows:,}")

        with c2:
            metric_card("Total Features", total_columns)

        with c3:
            metric_card("Numerical Features", len(numeric_columns))

        with c4:
            metric_card("Categorical Features", len(categorical_columns))

        c5, c6 = st.columns(2)

        with c5:
            metric_card("Missing Values", f"{total_missing:,}")

        with c6:
            metric_card("Duplicate Records", f"{total_duplicates:,}")

        st.markdown("---")

        # ----------------------------------------------------
        # AUTOMATED KEY FINDINGS
        # ----------------------------------------------------

        st.markdown("## 💡 Key Findings")

        findings = []

        if total_missing == 0:
            findings.append(
                "No missing values were found in the dataset."
            )
        else:
            findings.append(
                f"The dataset contains {total_missing:,} missing cells."
            )

        if total_duplicates == 0:
            findings.append(
                "No duplicate records were found."
            )
        else:
            findings.append(
                f"{total_duplicates:,} duplicate records were identified."
            )

        if numeric_columns:
            findings.append(
                f"The dataset contains {len(numeric_columns)} numerical "
                "features suitable for statistical analysis."
            )

        if categorical_columns:
            findings.append(
                f"The dataset contains {len(categorical_columns)} "
                "categorical features."
            )

        for column in categorical_columns:

            if df[column].notna().any():

                top_category = df[column].value_counts().idxmax()
                top_count = int(df[column].value_counts().max())

                findings.append(
                    f"{column}: '{top_category}' is the most frequent "
                    f"category, appearing {top_count:,} times."
                )

        for finding in findings:
            st.info(f"💡 {finding}")

        # Include observations generated by the existing engine.
        engine_observations = insights.get("observations", [])

        if engine_observations:

            st.markdown("### Additional Engine Insights")

            for observation in engine_observations:
                st.success(str(observation))

        st.markdown("---")

        # ----------------------------------------------------
        # CATEGORICAL ANALYSIS
        # ----------------------------------------------------

        st.markdown("## 🏷️ Categorical Analysis")

        if categorical_columns:

            selected_category = st.selectbox(
                "Select a categorical feature",
                categorical_columns,
                key="advanced_category_column"
            )

            category_counts = (
                df[selected_category]
                .fillna("Missing")
                .astype(str)
                .value_counts()
                .head(10)
                .rename_axis("Category")
                .reset_index(name="Count")
            )

            category_left, category_right = st.columns([3, 2])

            with category_left:

                fig = px.bar(
                    category_counts.sort_values("Count"),
                    x="Count",
                    y="Category",
                    orientation="h",
                    text="Count",
                    title=f"Top Categories in {selected_category}",
                    template="plotly_dark"
                )

                fig.update_layout(
                    height=420,
                    yaxis_title="",
                    xaxis_title="Number of Records"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="advanced_category_bar"
                )

            with category_right:

                fig = px.pie(
                    category_counts,
                    names="Category",
                    values="Count",
                    hole=0.48,
                    title="Category Share",
                    template="plotly_dark"
                )

                fig.update_layout(height=420)

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="advanced_category_pie"
                )

            st.markdown("### Category Statistics")

            category_stats = pd.DataFrame({
                "Metric": [
                    "Unique Categories",
                    "Most Frequent Category",
                    "Most Frequent Count"
                ],
                "Value": [
                    df[selected_category].nunique(),
                    str(df[selected_category].mode().iloc[0])
                    if not df[selected_category].mode().empty
                    else "N/A",
                    int(df[selected_category].value_counts().max())
                    if not df[selected_category].value_counts().empty
                    else 0
                ]
            })

            st.dataframe(
                category_stats,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("No categorical columns are available.")

        st.markdown("---")

        # ----------------------------------------------------
        # NUMERICAL ANALYSIS
        # ----------------------------------------------------

        st.markdown("## 📈 Numerical Analysis")

        if numeric_columns:

            selected_numeric = st.selectbox(
                "Select a numerical feature",
                numeric_columns,
                key="advanced_numeric_column"
            )

            numeric_series = pd.to_numeric(
                df[selected_numeric],
                errors="coerce"
            ).dropna()

            if not numeric_series.empty:

                n1, n2, n3, n4 = st.columns(4)

                with n1:
                    metric_card(
                        "Mean",
                        f"{numeric_series.mean():,.2f}"
                    )

                with n2:
                    metric_card(
                        "Median",
                        f"{numeric_series.median():,.2f}"
                    )

                with n3:
                    metric_card(
                        "Minimum",
                        f"{numeric_series.min():,.2f}"
                    )

                with n4:
                    metric_card(
                        "Maximum",
                        f"{numeric_series.max():,.2f}"
                    )

                numeric_left, numeric_right = st.columns(2)

                with numeric_left:

                    fig = px.histogram(
                        numeric_series,
                        x=numeric_series,
                        nbins=30,
                        marginal="box",
                        title=f"Distribution of {selected_numeric}",
                        template="plotly_dark"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key="advanced_numeric_histogram"
                    )

                with numeric_right:

                    fig = px.box(
                        numeric_series,
                        y=numeric_series,
                        points="outliers",
                        title=f"Box Plot of {selected_numeric}",
                        template="plotly_dark"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                        key="advanced_numeric_box"
                    )

                st.markdown("### Detailed Numerical Statistics")

                stats_df = numeric_series.describe().to_frame(
                    name="Value"
                )

                st.dataframe(
                    stats_df,
                    use_container_width=True
                )

            else:
                st.info("No valid numerical values in this column.")

        else:
            st.info("No numerical columns are available.")

        st.markdown("---")

        # ----------------------------------------------------
        # OUTLIER ANALYSIS
        # ----------------------------------------------------

        st.markdown("## 🚨 Outlier Analysis")

        if numeric_columns:

            outlier_records = []
            outlier_row_masks = []

            for column in numeric_columns:

                series = pd.to_numeric(
                    df[column],
                    errors="coerce"
                )

                valid = series.dropna()

                if valid.empty:
                    continue

                q1 = valid.quantile(0.25)
                q3 = valid.quantile(0.75)
                iqr = q3 - q1

                lower_limit = q1 - 1.5 * iqr
                upper_limit = q3 + 1.5 * iqr

                mask = (
                    (series < lower_limit)
                    | (series > upper_limit)
                ).fillna(False)

                count = int(mask.sum())

                outlier_row_masks.append(mask)

                outlier_records.append({
                    "Column": column,
                    "Lower Limit": round(lower_limit, 3),
                    "Upper Limit": round(upper_limit, 3),
                    "Outlier Count": count,
                    "Outlier Percentage": round(
                        (count / len(valid)) * 100,
                        2
                    )
                })

            if outlier_records:

                outlier_df = pd.DataFrame(outlier_records)

                total_outlier_cells = int(
                    outlier_df["Outlier Count"].sum()
                )

                if outlier_row_masks:

                    combined_mask = pd.concat(
                        outlier_row_masks,
                        axis=1
                    ).any(axis=1)

                    unique_outlier_rows = int(
                        combined_mask.sum()
                    )

                else:
                    unique_outlier_rows = 0

                o1, o2 = st.columns(2)

                with o1:
                    metric_card(
                        "Outlier Values",
                        f"{total_outlier_cells:,}"
                    )

                with o2:
                    metric_card(
                        "Records with Outliers",
                        f"{unique_outlier_rows:,}"
                    )

                st.markdown("### Outlier Summary by Column")

                st.dataframe(
                    outlier_df,
                    use_container_width=True,
                    hide_index=True
                )

                fig = px.bar(
                    outlier_df,
                    x="Column",
                    y="Outlier Count",
                    text="Outlier Count",
                    title="Outlier Distribution Across Features",
                    template="plotly_dark"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="advanced_outlier_chart"
                )

                st.caption(
                    "Outliers are identified using the 1.5 × IQR rule. "
                    "These are statistical flags, not necessarily errors."
                )

                with st.expander("View Records Containing Outliers"):

                    outlier_rows = df.loc[combined_mask].copy()

                    st.dataframe(
                        outlier_rows,
                        use_container_width=True
                    )

            else:
                st.info("No valid numerical data for outlier analysis.")

        else:
            st.info("Outlier analysis requires numerical columns.")

        st.markdown("---")

        # ----------------------------------------------------
        # CORRELATION ANALYSIS
        # ----------------------------------------------------

        st.markdown("## 🔗 Correlation Analysis")

        if len(numeric_columns) >= 2:

            correlation_matrix = df[
                numeric_columns
            ].corr(numeric_only=True)

            fig = px.imshow(
                correlation_matrix,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Feature Correlation Heatmap",
                template="plotly_dark"
            )

            fig.update_layout(height=600)

            st.plotly_chart(
                fig,
                use_container_width=True,
                key="advanced_correlation_heatmap"
            )

            st.markdown("### Strongest Correlations")

            correlation_pairs = []

            for i in range(len(correlation_matrix.columns)):

                for j in range(i + 1, len(correlation_matrix.columns)):

                    column_a = correlation_matrix.columns[i]
                    column_b = correlation_matrix.columns[j]

                    value = correlation_matrix.iloc[i, j]

                    if pd.notna(value):

                        correlation_pairs.append({
                            "Feature 1": column_a,
                            "Feature 2": column_b,
                            "Correlation": round(float(value), 3)
                        })

            correlation_df = pd.DataFrame(correlation_pairs)

            if not correlation_df.empty:

                correlation_df["Absolute Correlation"] = (
                    correlation_df["Correlation"].abs()
                )

                correlation_df = (
                    correlation_df
                    .sort_values(
                        "Absolute Correlation",
                        ascending=False
                    )
                    .drop(columns=["Absolute Correlation"])
                )

                st.dataframe(
                    correlation_df.head(10),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No valid correlation pairs found.")

        else:
            st.info(
                "At least two numerical columns are required "
                "for correlation analysis."
            )

        st.markdown("---")

        # ----------------------------------------------------
        # ORIGINAL ENGINE OUTPUT
        # ----------------------------------------------------

        with st.expander("🔍 View Detailed Engine Insights"):

            st.markdown("### Numerical Insights")

            numerical = insights.get(
                "numerical_insights",
                {}
            )

            if numerical:
                st.dataframe(
                    pd.DataFrame(numerical).T,
                    use_container_width=True
                )
            else:
                st.info("No numerical insights available.")

            st.markdown("### Categorical Insights")

            categorical = insights.get(
                "categorical_insights",
                {}
            )

            if categorical:

                for column, details in categorical.items():

                    with st.expander(str(column)):

                        if isinstance(details, dict):
                            st.json(details)
                        else:
                            st.write(details)

            else:
                st.info("No categorical insights available.")

            st.markdown("### Original Outlier Analysis")

            original_outliers = insights.get(
                "outlier_analysis",
                {}
            )

            if original_outliers:
                st.dataframe(
                    pd.DataFrame(original_outliers).T,
                    use_container_width=True
                )
            else:
                st.info("No engine outlier results available.")

            st.markdown("### Correlation Insights")

            correlations = insights.get(
                "correlation_insights",
                []
            )

            if correlations:

                if isinstance(correlations, list):

                    for item in correlations:
                        st.info(str(item))

                else:
                    st.write(correlations)

            else:
                st.info("No additional correlation insights.")

    except Exception as e:

        st.error(
            f"Unable to generate advanced insights: {e}"
        )




# ============================================================
# INTERACTIVE DATASET COMPARISON
# ============================================================

elif page == "Dataset Comparison":

    st.markdown("""
    <div class="hero">
        <h1>Compare dataset versions</h1>
        <p>Upload an original and updated file to reveal record changes, schema differences and quality shifts.</p>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:

        st.markdown("### Dataset A")

        file_a = st.file_uploader(
            "Upload the original dataset",
            type=["csv", "xlsx", "xls"],
            key="comparison_file_a"
        )

    with col_b:

        st.markdown("### Dataset B")

        file_b = st.file_uploader(
            "Upload the updated dataset",
            type=["csv", "xlsx", "xls"],
            key="comparison_file_b"
        )

    if file_a is not None and file_b is not None:

        try:

            df_a = read_upload(file_a)
            df_b = read_upload(file_b)

            if df_a.empty or df_b.empty:

                st.warning("One or both uploaded datasets are empty.")
                st.stop()

            st.markdown("### Dataset Preview")

            preview_a, preview_b = st.columns(2)

            with preview_a:

                st.caption(
                    f"Dataset A — {len(df_a)} rows × {len(df_a.columns)} columns"
                )

                st.dataframe(
                    df_a.head(),
                    use_container_width=True
                )

            with preview_b:

                st.caption(
                    f"Dataset B — {len(df_b)} rows × {len(df_b.columns)} columns"
                )

                st.dataframe(
                    df_b.head(),
                    use_container_width=True
                )

            common_keys = [
                column
                for column in df_a.columns
                if column in df_b.columns
            ]

            if not common_keys:

                st.error(
                    "No common columns found. The datasets cannot be matched."
                )
                st.stop()

            st.markdown("### Matching Configuration")

            key = st.selectbox(
                "Select the unique ID / matching column",
                common_keys,
                key="comparison_key"
            )

            st.caption(
                "Choose a column that uniquely identifies each record "
                "in both datasets, such as Employee ID or Order ID."
            )

            if st.button(
                "🔍 Compare Datasets",
                type="primary",
                use_container_width=True,
                key="run_comparison"
            ):

                try:

                    comparison = compare_data(
                        df_a,
                        df_b,
                        key
                    )

                    st.session_state["comparison_result"] = comparison
                    st.session_state["comparison_df_a"] = df_a.copy()
                    st.session_state["comparison_df_b"] = df_b.copy()
                    st.session_state["comparison_name_a"] = file_a.name
                    st.session_state["comparison_name_b"] = file_b.name

                    st.session_state["comparison_signature"] = (
                        file_signature(file_a),
                        file_signature(file_b),
                        key
                    )

                    st.session_state.pop("comparison_pdf_report", None)

                    st.success("Dataset comparison completed.")

                except Exception as e:

                    st.error(
                        f"Comparison failed: {e}"
                    )

            current_signature = (
                file_signature(file_a),
                file_signature(file_b),
                key
            )

            comparison = st.session_state.get(
                "comparison_result"
            )

            saved_signature = st.session_state.get(
                "comparison_signature"
            )

            if comparison is not None and saved_signature == current_signature:

                st.markdown("---")

                st.markdown("## Comparison Results")

                added_count = len(comparison["added"])
                removed_count = len(comparison["removed"])
                changed_count = len(comparison["changed"])
                shared_count = comparison["shared"]
                unchanged_count = max(0, shared_count - changed_count)

                c1, c2, c3, c4 = st.columns(4)

                with c1:
                    metric_card("Added Records", added_count)

                with c2:
                    metric_card("Removed Records", removed_count)

                with c3:
                    metric_card("Changed Records", changed_count)

                with c4:
                    metric_card("Unchanged Records", unchanged_count)

                st.markdown("### Record Changes")

                chart_data = pd.DataFrame({
                    "Change Type": [
                        "Added",
                        "Removed",
                        "Changed",
                        "Unchanged"
                    ],
                    "Records": [
                        added_count,
                        removed_count,
                        changed_count,
                        unchanged_count
                    ]
                })

                fig = px.bar(
                    chart_data,
                    x="Change Type",
                    y="Records",
                    color="Change Type",
                    title="Dataset Change Summary",
                    template="plotly_dark"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                tab_added, tab_removed, tab_changed, tab_schema, tab_stats, tab_quality = st.tabs([
                    "➕ Added",
                    "➖ Removed",
                    "✏️ Changed",
                    "🧩 Schema",
                    "📊 Statistics",
                    "🛡️ Data Quality"
                ])

                # ----------------------------------------------------
                # ADDED RECORDS
                # ----------------------------------------------------

                with tab_added:

                    st.markdown("### Newly Added Records")

                    if added_count:

                        st.dataframe(
                            comparison["added"],
                            use_container_width=True
                        )

                        st.download_button(
                            "⬇️ Download Added Records",
                            comparison["added"].to_csv(index=False).encode("utf-8"),
                            "added_records.csv",
                            "text/csv",
                            key="download_added"
                        )

                    else:
                        st.success("No new records found.")

                # ----------------------------------------------------
                # REMOVED RECORDS
                # ----------------------------------------------------

                with tab_removed:

                    st.markdown("### Removed Records")

                    if removed_count:

                        st.dataframe(
                            comparison["removed"],
                            use_container_width=True
                        )

                        st.download_button(
                            "⬇️ Download Removed Records",
                            comparison["removed"].to_csv(index=False).encode("utf-8"),
                            "removed_records.csv",
                            "text/csv",
                            key="download_removed"
                        )

                    else:
                        st.success("No removed records found.")

                # ----------------------------------------------------
                # MODIFIED RECORDS
                # ----------------------------------------------------

                with tab_changed:

                    st.markdown("### Modified Records")

                    if changed_count:

                        st.dataframe(
                            comparison["changed"],
                            use_container_width=True
                        )

                        st.markdown("### Cell-Level Changes")

                        st.dataframe(
                            comparison["changed_cells"],
                            use_container_width=True
                        )

                        st.download_button(
                            "⬇️ Download Changed Records",
                            comparison["changed"].to_csv(index=False).encode("utf-8"),
                            "changed_records.csv",
                            "text/csv",
                            key="download_changed"
                        )

                    else:
                        st.success("No modified records found.")

                                        # ----------------------------------------------------
                # SCHEMA COMPARISON
                # ----------------------------------------------------

                with tab_schema:

                    st.markdown("### Schema Changes")

                    s1, s2 = st.columns(2)

                    with s1:

                        st.markdown("**Columns Added**")

                        if comparison["added_columns"]:
                            st.write(comparison["added_columns"])
                        else:
                            st.success("No columns added.")

                    with s2:

                        st.markdown("**Columns Removed**")

                        if comparison["removed_columns"]:
                            st.write(comparison["removed_columns"])
                        else:
                            st.success("No columns removed.")

                    st.markdown("### Data Type Changes")

                    if not comparison["dtype_changes"].empty:

                        st.dataframe(
                            comparison["dtype_changes"],
                            use_container_width=True
                        )

                    else:
                        st.success("No data type changes found.")

                # ----------------------------------------------------
                # STATISTICAL COMPARISON
                # ----------------------------------------------------

                with tab_stats:

                    st.markdown("### Numerical Statistics Comparison")

                    numerical = comparison["numerical_comparison"]

                    if not numerical.empty:

                        st.dataframe(
                            numerical,
                            use_container_width=True
                        )

                        selected_numeric = st.selectbox(
                            "Select numerical column for comparison",
                            numerical["Column"].unique().tolist(),
                            key="comparison_numeric_column"
                        )

                        selected_stats = numerical[
                            numerical["Column"] == selected_numeric
                        ]

                        fig = px.bar(
                            selected_stats,
                            x="Statistic",
                            y=["Dataset A", "Dataset B"],
                            barmode="group",
                            title=f"Statistical Comparison: {selected_numeric}",
                            template="plotly_dark"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    else:
                        st.info(
                            "No common numerical columns available for comparison."
                        )

                    st.markdown("### Categorical Distribution Comparison")

                    categorical = comparison["categorical_comparison"]

                    if not categorical.empty:

                        st.dataframe(
                            categorical,
                            use_container_width=True
                        )

                        selected_category = st.selectbox(
                            "Select categorical column",
                            categorical["Column"].unique().tolist(),
                            key="comparison_category_column"
                        )

                        category_data = categorical[
                            categorical["Column"] == selected_category
                        ]

                        fig = px.bar(
                            category_data,
                            x="Category",
                            y=["Dataset A", "Dataset B"],
                            barmode="group",
                            title=f"Category Distribution: {selected_category}",
                            template="plotly_dark"
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    else:
                        st.info(
                            "No common categorical columns available for comparison."
                        )

                # ----------------------------------------------------
                # DATA QUALITY COMPARISON
                # ----------------------------------------------------

                with tab_quality:

                    st.markdown("### Data Quality Comparison")

                    quality_data = pd.DataFrame({
                        "Metric": [
                            "Rows",
                            "Columns",
                            "Missing Values",
                            "Duplicate Rows"
                        ],
                        "Dataset A": [
                            comparison["rows_a"],
                            comparison["columns_a"],
                            comparison["missing_a"],
                            comparison["duplicates_a"]
                        ],
                        "Dataset B": [
                            comparison["rows_b"],
                            comparison["columns_b"],
                            comparison["missing_b"],
                            comparison["duplicates_b"]
                        ]
                    })

                    st.dataframe(
                        quality_data,
                        use_container_width=True
                    )

                    st.markdown("### Quality Changes")

                    qa, qb = st.columns(2)

                    with qa:

                        st.metric(
                            "Missing Values Difference",
                            comparison["missing_b"] - comparison["missing_a"],
                            help="Dataset B minus Dataset A"
                        )

                    with qb:

                        st.metric(
                            "Duplicate Rows Difference",
                            comparison["duplicates_b"] - comparison["duplicates_a"],
                            help="Dataset B minus Dataset A"
                        )

                # ----------------------------------------------------
                # COMPARISON EXPORT
                # ----------------------------------------------------

                st.markdown("---")

                st.markdown("### Export Comparison Report")

                export_data = {
                    "summary": {
                        "matching_column": key,
                        "dataset_a_rows": comparison["rows_a"],
                        "dataset_b_rows": comparison["rows_b"],
                        "added_records": added_count,
                        "removed_records": removed_count,
                        "changed_records": changed_count,
                        "unchanged_records": unchanged_count,
                        "shared_records": shared_count,
                        "added_columns": comparison["added_columns"],
                        "removed_columns": comparison["removed_columns"]
                    },
                    "data_quality": {
                        "missing_values_a": comparison["missing_a"],
                        "missing_values_b": comparison["missing_b"],
                        "duplicate_rows_a": comparison["duplicates_a"],
                        "duplicate_rows_b": comparison["duplicates_b"]
                    },
                    "changed_cells": comparison["changed_cells"].to_dict(
                        orient="records"
                    )
                }

                st.download_button(
                    "⬇️ Download Comparison Summary (JSON)",
                    json.dumps(
                        export_data,
                        indent=4,
                        default=str
                    ),
                    "dataset_comparison_report.json",
                    "application/json",
                    key="download_comparison_json"
                )

                # ====================================================
                # COMPARISON PDF REPORT
                # ====================================================

                st.markdown("### 📄 Comparison PDF Report")

                st.write(
                    "Generate a separate PDF containing both datasets, "
                    "record-level changes, schema differences, statistics "
                    "and data-quality comparisons."
                )

                if st.button(
                    "Generate Comparison PDF",
                    type="primary",
                    key="generate_comparison_pdf"
                ):

                    try:

                        comparison_pdf = generate_comparison_pdf(
                            df_a=st.session_state["comparison_df_a"],
                            df_b=st.session_state["comparison_df_b"],
                            comparison=comparison,
                            matching_key=key,
                            dataset_a_name=st.session_state.get(
                                "comparison_name_a",
                                "Dataset A"
                            ),
                            dataset_b_name=st.session_state.get(
                                "comparison_name_b",
                                "Dataset B"
                            )
                        )

                        st.session_state["comparison_pdf_report"] = comparison_pdf

                        st.success(
                            "Dataset Comparison PDF generated successfully."
                        )

                    except Exception as e:

                        st.error(
                            f"Comparison PDF generation failed: {e}"
                        )

                if st.session_state.get("comparison_pdf_report"):

                    st.download_button(
                        "⬇️ Download Dataset Comparison PDF",
                        data=st.session_state["comparison_pdf_report"],
                        file_name="Tablify_Dataset_Comparison_Report.pdf",
                        mime="application/pdf",
                        key="download_comparison_pdf"
                    )

        except Exception as e:

            st.error(
                f"Unable to process comparison datasets: {e}"
            )

    else:

        st.info(
            "Upload both Dataset A and Dataset B to begin comparison."
        )


# ============================================================
# PDF DATA INTELLIGENCE REPORT
# ============================================================

if df is not None and not df.empty:

    st.markdown("---")
    st.markdown("## 📄 Data Intelligence Report")

    st.write(
        "Generate a downloadable PDF report containing dataset statistics, "
        "data quality, cleaning results, anomaly detection and advanced insights."
    )

    if st.button(
        "Generate PDF Report",
        type="primary",
        key="generate_pdf_report"
    ):

        st.session_state.pop("pdf_report", None)

        try:
            current_profile = profile_dataset(df)

            cleaning_report = st.session_state.get(
                "cleaning_report",
                {
                    "duplicates_removed": 0,
                    "missing_values_filled": 0
                }
            )

            anomaly_df = st.session_state.get("anomaly_df")
            current_insights = generate_advanced_insights(df)

            pdf_bytes = generate_pdf_report(
                df=df,
                profile=current_profile,
                cleaning_report=cleaning_report,
                anomaly_df=anomaly_df,
                insights=current_insights
            )

            if pdf_bytes is None:
                raise ValueError("PDF generator returned None.")

            if isinstance(pdf_bytes, bytearray):
                pdf_bytes = bytes(pdf_bytes)

            if not isinstance(pdf_bytes, bytes):
                raise TypeError(
                    f"Expected bytes, received {type(pdf_bytes)}"
                )

            if not pdf_bytes.startswith(b"%PDF"):
                raise ValueError("Generated output is not a valid PDF.")

            st.session_state["pdf_report"] = pdf_bytes
            st.success("✅ PDF report generated successfully!")

        except Exception as e:
            st.session_state.pop("pdf_report", None)
            st.error(f"PDF generation failed: {e}")

    # Display exactly one download button
    pdf_data = st.session_state.get("pdf_report")

    if isinstance(pdf_data, bytes) and pdf_data.startswith(b"%PDF"):

        st.download_button(
            label="⬇️ Download Data Intelligence Report",
            data=pdf_data,
            file_name="Tablify_Data_Intelligence_Report.pdf",
            mime="application/pdf",
            key="download_pdf_report",
            use_container_width=True
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#8c96aa; padding:15px;">
        <h4>📊 Tablify</h4>
        <p>Intelligent Data Analysis Workspace</p>
        <p>Built with Python, Pandas, Plotly and Streamlit</p>
        <small>Transforming Data into Intelligence</small>
    </div>
    """,
    unsafe_allow_html=True
)
