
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
from src.reports.pdf_report import generate_pdf_report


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
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
.main {
    background: #111111;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: #191c2a;
}

.hero {
    padding: 28px;
    border-radius: 16px;
    background: linear-gradient(120deg, #242b4c, #30204d);
    margin-bottom: 20px;
}

.metric-card {
    background: #1d2637;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #30394d;
    min-height: 105px;
}

.metric-label {
    color: #b8c2d5;
    font-size: 14px;
}

.metric-value {
    font-size: 29px;
    font-weight: bold;
    margin-top: 8px;
}

.insight-card {
    background: #20283a;
    border-left: 4px solid #8b75e8;
    padding: 14px;
    border-radius: 8px;
    margin-bottom: 9px;
}

.comparison-card {
    background: #20283a;
    padding: 16px;
    border-radius: 12px;
    border: 1px solid #38445d;
    margin-bottom: 10px;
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
        raise ValueError("The matching column must exist in both datasets.")

    if a[key].isna().any() or b[key].isna().any():
        raise ValueError("The matching column contains missing values.")

    if a[key].duplicated().any() or b[key].duplicated().any():
        raise ValueError(
            "The matching column must contain unique values in both datasets."
        )

    # Normalize IDs to strings for matching across compatible dtype changes.
    a_work = a.copy()
    b_work = b.copy()

    a_work[key] = a_work[key].astype(str)
    b_work[key] = b_work[key].astype(str)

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

    # Schema comparison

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

    # Numerical statistics comparison

    numerical_comparison = []

    numeric_columns = [
        c for c in common_columns
        if pd.api.types.is_numeric_dtype(a[c])
        and pd.api.types.is_numeric_dtype(b[c])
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

            if pd.notna(series_a) and pd.notna(series_b) and series_a != 0:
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

    # Categorical distribution comparison

    categorical_comparison = []

    categorical_columns = [
        c for c in common_columns
        if (
            pd.api.types.is_object_dtype(a[c])
            or isinstance(a[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(a[c])
        )
        and (
            pd.api.types.is_object_dtype(b[c])
            or isinstance(b[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_string_dtype(b[c])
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

with st.sidebar:

    st.markdown("# 📊 Tablify")
    st.caption("INTELLIGENT DATA WORKSPACE")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Dataset Overview",
            "Data Cleaning",
            "Exploratory Data Analysis",
            "Anomaly Detection",
            "Data Profile",
            "Advanced Insights",
            "Dataset Comparison"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("TABLIFY v3.1")
    st.caption("Intelligent Data Analysis Workspace")


# ============================================================
# HEADER
# ============================================================

st.title("📊 Tablify")

st.markdown(
    "Transform raw datasets into meaningful insights."
)

st.divider()


# ============================================================
# PRIMARY DATASET UPLOAD
# ============================================================

uploaded = st.file_uploader(
    "Upload your primary dataset",
    type=["csv", "xlsx", "xls"],
    key="primary_dataset_upload"
)

if uploaded is None:

    st.info("Upload a CSV or Excel dataset to get started.")
    st.stop()

try:

    df = read_upload(uploaded)

except Exception as e:

    st.error(f"Unable to load dataset: {e}")
    st.stop()

if df is None or df.empty:

    st.warning("The uploaded dataset is empty.")
    st.stop()


# ============================================================
# SESSION STATE RESET
# ============================================================

signature = (
    uploaded.name,
    uploaded.size,
    file_signature(uploaded)
)

if st.session_state.get("primary_signature") != signature:

    st.session_state["primary_signature"] = signature

    for k in (
        "cleaned_df",
        "cleaning_report",
        "anomaly_df",
        "pdf_report",
        "advanced_insights"
    ):
        st.session_state.pop(k, None)


# ============================================================
# COMMON DATASET INFORMATION
# ============================================================

profile = profile_dataset(df)

rows = len(df)
cols = len(df.columns)

missing = int(df.isnull().sum().sum())
duplicates = int(df.duplicated().sum())

cells = df.size

quality = (
    max(
        0,
        min(
            100,
            100 * (1 - (missing + duplicates) / cells)
        )
    )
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

    st.title("🧹 Data Cleaning")

    st.write(
        "Remove duplicate records and handle missing values."
    )

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    if st.button(
        "Clean Dataset",
        key="clean_dataset_button"
    ):

        try:
            cleaned, report = clean_dataset(df)

            st.session_state["cleaned_df"] = cleaned
            st.session_state["cleaning_report"] = report
            st.session_state.pop("pdf_report", None)

        except Exception as e:
            st.error(f"Cleaning failed: {e}")

    if "cleaned_df" in st.session_state:

        cleaned = st.session_state["cleaned_df"]
        report = st.session_state["cleaning_report"]

        a, b, c = st.columns(3)

        with a:
            metric_card(
                "Duplicates Removed",
                report["duplicates_removed"]
            )

        with b:
            metric_card(
                "Missing Values Filled",
                report["missing_values_filled"]
            )

        with c:
            metric_card(
                "Remaining Rows",
                len(cleaned)
            )

        st.markdown("### Cleaned Dataset")

        st.dataframe(
            cleaned,
            use_container_width=True
        )

        st.download_button(
            "⬇️ Download Cleaned Dataset",
            cleaned.to_csv(index=False).encode("utf-8"),
            "cleaned_dataset.csv",
            "text/csv",
            key="download_cleaned_dataset"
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


# ============================================================
# ADVANCED INSIGHTS
# ============================================================

elif page == "Advanced Insights":

    st.title("🧠 Advanced Data Insights")

    st.write(
        "Discover deeper patterns, statistical observations and potential data issues."
    )

    try:

        insights = generate_advanced_insights(df)

        st.markdown("### Dataset Overview")

        overview = insights.get("overview", {})

        if overview:

            c1, c2, c3 = st.columns(3)

            with c1:
                metric_card(
                    "Rows",
                    overview.get("rows", len(df))
                )

            with c2:
                metric_card(
                    "Columns",
                    overview.get("columns", len(df.columns))
                )

            with c3:
                metric_card(
                    "Missing Values",
                    overview.get(
                        "missing_values",
                        int(df.isna().sum().sum())
                    )
                )

        st.markdown("### Numerical Insights")

        numerical = insights.get("numerical_insights", {})

        if numerical:

            numerical_df = pd.DataFrame(numerical).T

            st.dataframe(
                numerical_df,
                use_container_width=True
            )

        else:
            st.info("No numerical insights available.")

        st.markdown("### Categorical Insights")

        categorical = insights.get("categorical_insights", {})

        if categorical:

            for column, details in categorical.items():

                with st.expander(
                    f"📊 {column}",
                    expanded=False
                ):

                    if isinstance(details, dict):

                        st.json(details)

                    else:

                        st.write(details)

        else:
            st.info("No categorical insights available.")

        st.markdown("### Outlier Analysis")

        outliers = insights.get("outlier_analysis", {})

        if outliers:

            st.dataframe(
                pd.DataFrame(outliers).T,
                use_container_width=True
            )

        else:
            st.info("No outlier analysis available.")

        st.markdown("### Correlation Insights")

        correlations = insights.get("correlation_insights", [])

        if correlations:

            if isinstance(correlations, list):

                for item in correlations:

                    st.markdown(
                        f"""
                        <div class="insight-card">
                            {item}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            else:
                st.write(correlations)

        else:
            st.info("No significant correlation insights available.")

        st.markdown("### Automated Observations")

        observations = insights.get("observations", [])

        if observations:

            for observation in observations:

                st.markdown(
                    f"""
                    <div class="insight-card">
                        💡 {observation}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:
            st.info("No additional observations generated.")

    except Exception as e:

        st.error(
            f"Unable to generate advanced insights: {e}"
        )


# ============================================================
# INTERACTIVE DATASET COMPARISON
# ============================================================

elif page == "Dataset Comparison":

    st.title("🔄 Dataset Comparison")

    st.write(
        "Compare two versions of a dataset to identify added, removed "
        "and modified records, schema changes and statistical differences."
    )

    st.markdown("---")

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

                    st.session_state["comparison_signature"] = (
                        file_signature(file_a),
                        file_signature(file_b),
                        key
                    )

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

                unchanged_count = max(
                    0,
                    shared_count - changed_count
                )

                m1, m2, m3, m4 = st.columns(4)

                with m1:
                    metric_card("Added Records", added_count)

                with m2:
                    metric_card("Removed Records", removed_count)

                with m3:
                    metric_card("Changed Records", changed_count)

                with m4:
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

                # ====================================================
                # COMPARISON EXPORT
                # ====================================================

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

        st.session_state["pdf_report"] = pdf_bytes

        st.success("PDF report generated successfully.")

    except Exception as e:

        st.error(
            f"PDF generation failed: {e}"
        )

if "pdf_report" in st.session_state:

    st.download_button(
        "⬇️ Download Data Intelligence Report",
        data=st.session_state["pdf_report"],
        file_name="Tablify_Data_Intelligence_Report.pdf",
        mime="application/pdf",
        key="download_pdf_report"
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
