import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Data Quality & ML Readiness Analyzer",
    layout="wide"
)

st.title("📊 Data Quality & ML Readiness Analyzer")

st.write(
    """
Upload a dataset and receive:

✔ Data Quality Score

✔ ML Readiness Score

✔ Data Issues Report

✔ Column Recommendations

✔ Automated One-Click Smart Cleaning & Feature Encoding
"""
)

# ---------------------------------------------------
# FILE UPLOAD
# ---------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload Dataset",
    type=["csv", "xlsx", "xls"]
)

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

if uploaded_file:

    try:

        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        rows, cols = df.shape

        st.write(f"Rows: {rows}")
        st.write(f"Columns: {cols}")

        # =====================================================
        # DATA QUALITY ANALYSIS
        # =====================================================

        st.header("📋 Data Quality Assessment")

        issues = []

        total_cells = rows * cols

        # ---------------------------------------------
        # Missing Values
        # ---------------------------------------------

        missing_count = df.isnull().sum().sum()

        missing_pct = (
            missing_count / total_cells * 100
            if total_cells > 0 else 0
        )

        # ---------------------------------------------
        # Duplicate Rows
        # ---------------------------------------------

        duplicate_count = df.duplicated().sum()

        duplicate_pct = (
            duplicate_count / rows * 100
            if rows > 0 else 0
        )

        # ---------------------------------------------
        # Constant Columns
        # ---------------------------------------------

        constant_cols = []

        for col in df.columns:
            if df[col].nunique(dropna=False) == 1:
                constant_cols.append(col)

        constant_pct = (
            len(constant_cols) / cols * 100
            if cols > 0 else 0
        )

        # ---------------------------------------------
        # High Missing Columns
        # ---------------------------------------------

        high_missing_cols = []

        for col in df.columns:

            pct = df[col].isnull().mean() * 100

            if pct > 40:
                high_missing_cols.append(col)

        high_missing_pct = (
            len(high_missing_cols) / cols * 100
            if cols > 0 else 0
        )

        # ---------------------------------------------
        # High Cardinality Columns
        # ---------------------------------------------

        high_cardinality_cols = []

        for col in df.select_dtypes(include="object"):

            unique_ratio = (
                    df[col].nunique() / len(df)
            )

            if unique_ratio > 0.80:
                high_cardinality_cols.append(col)

        # ---------------------------------------------
        # Numeric Outliers
        # ---------------------------------------------

        outlier_count = 0

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns

        for col in numeric_cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            outliers = df[
                (df[col] < lower)
                | (df[col] > upper)
                ]

            outlier_count += len(outliers)

        numeric_cells = len(df) * len(numeric_cols)

        outlier_pct = (
            outlier_count / numeric_cells * 100
            if numeric_cells > 0 else 0
        )

        # ---------------------------------------------
        # Correlation Issues
        # ---------------------------------------------

        high_corr_pairs = []

        if len(numeric_cols) > 1:

            corr_matrix = df[numeric_cols].corr().abs()

            for i in range(len(corr_matrix.columns)):
                for j in range(i):

                    if corr_matrix.iloc[i, j] > 0.95:
                        high_corr_pairs.append(
                            (
                                corr_matrix.columns[i],
                                corr_matrix.columns[j]
                            )
                        )

        corr_pct = (
                           len(high_corr_pairs) / max(1, cols)
                   ) * 100

        # =====================================================
        # DATA QUALITY SCORE
        # =====================================================

        score = 100

        score -= missing_pct * 0.20
        score -= duplicate_pct * 0.15
        score -= outlier_pct * 0.15
        score -= constant_pct * 0.10
        score -= high_missing_pct * 0.10
        score -= corr_pct * 0.05

        score = round(max(score, 0), 2)

        # =====================================================
        # ML READINESS SCORE
        # =====================================================

        ml_score = 100

        ml_score -= missing_pct * 0.30
        ml_score -= outlier_pct * 0.20
        ml_score -= duplicate_pct * 0.15

        if len(high_cardinality_cols) > 0:
            ml_score -= 10

        if len(high_corr_pairs) > 0:
            ml_score -= 10

        ml_score = round(max(ml_score, 0), 2)

        # =====================================================
        # DISPLAY SCORES
        # =====================================================

        c1, c2 = st.columns(2)

        with c1:
            st.metric(
                "Data Quality Score",
                f"{score}%"
            )

        with c2:
            st.metric(
                "ML Readiness Score",
                f"{ml_score}%"
            )

        st.progress(score / 100)

        # =====================================================
        # COLUMN REPORT
        # =====================================================

        st.header("🔍 Column Diagnostics")

        report = []

        for col in df.columns:

            problems = []

            missing = df[col].isnull().mean() * 100

            if missing > 20:
                problems.append(
                    f"{missing:.1f}% Missing Values"
                )

            if col in constant_cols:
                problems.append(
                    "Constant Column"
                )

            if col in high_missing_cols:
                problems.append(
                    "High Missing Rate"
                )

            if col in high_cardinality_cols:
                problems.append(
                    "High Cardinality"
                )

            report.append([
                col,
                df[col].dtype,
                ", ".join(problems)
                if problems
                else "No Issues"
            ])

        report_df = pd.DataFrame(
            report,
            columns=[
                "Column",
                "Data Type",
                "Issues Found"
            ]
        )

        st.dataframe(
            report_df,
            use_container_width=True
        )

        # =====================================================
        # SUMMARY OF ISSUES
        # =====================================================

        st.header("⚠ Dataset Issues")

        st.write(
            f"Missing Values: {missing_count}"
        )

        st.write(
            f"Duplicate Rows: {duplicate_count}"
        )

        st.write(
            f"Constant Columns: {len(constant_cols)}"
        )

        st.write(
            f"High Missing Columns: {len(high_missing_cols)}"
        )

        st.write(
            f"High Cardinality Columns: {len(high_cardinality_cols)}"
        )

        st.write(
            f"Outliers Detected: {outlier_count}"
        )

        # =====================================================
        # CORRELATION MATRIX
        # =====================================================

        if len(numeric_cols) > 1:
            st.header("📈 Correlation Matrix")

            fig, ax = plt.subplots(
                figsize=(10, 6)
            )

            sns.heatmap(
                df[numeric_cols].corr(),
                annot=True,
                cmap="coolwarm",
                ax=ax
            )

            st.pyplot(fig)

        # =====================================================
        # RECOMMENDATIONS
        # =====================================================

        st.header("💡 Recommendations")

        if missing_pct > 10:
            st.warning(
                "Consider imputing missing values."
            )

        if duplicate_count > 0:
            st.warning(
                "Remove duplicate rows."
            )

        if len(constant_cols) > 0:
            st.warning(
                f"Remove constant columns: {constant_cols}"
            )

        if len(high_cardinality_cols) > 0:
            st.warning(
                f"Review high-cardinality columns: {high_cardinality_cols}"
            )

        if len(high_corr_pairs) > 0:
            st.warning(
                "Highly correlated features detected."
            )

        # =====================================================
        # AUTOMATED SMART CLEANING SECTION
        # =====================================================
        st.header("✨ Automated One-Click Smart Cleaning")
        st.write(
            "Configure your preferences below to sanitize your pipeline, fix formats, and resolve categorical encoding.")

        if "cleaned_df" not in st.session_state:
            st.session_state.cleaned_df = None

        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            impute_strategy = st.selectbox(
                "Missing Values Imputation Strategy",
                options=["Mean Imputation", "Median Imputation", "Mode Imputation", "Drop Rows with Missing Values"]
            )
        with cc2:
            outlier_strategy = st.selectbox(
                "Numerical Outliers Resolution Strategy",
                options=["Cap Outliers (IQR Method)", "Drop Rows with Outliers", "Keep Outliers Intact"]
            )
        with cc3:
            duplicate_strategy = st.selectbox(
                "Handling Duplicate Rows",
                options=["Remove All Duplicates", "Ignore / Keep Duplicates"]
            )

        # --- ENCODING OPTIONS SELECTION ---
        st.write("##### 🛠 Categorical Encoding Strategies")
        ec1, ec2 = st.columns([1, 2])
        with ec1:
            encoding_strategy = st.selectbox(
                "Categorical Columns Encoding Option",
                options=["Keep Unchanged (Raw Strings)", "Label Encoding", "One-Hot Encoding"]
            )

        if st.button("🚀 Execute Smart Data Cleanse"):
            cleaned_data = df.copy()

            # --- DYNAMIC TYPE CORRECTION ENGINE ---
            for col in cleaned_data.columns:
                if cleaned_data[col].dtype == 'object':
                    try:
                        test_series = cleaned_data[col].astype(str).str.replace(r'[^\d\.\-]', '', regex=True)
                        numeric_converted = pd.to_numeric(test_series, errors='coerce')

                        if numeric_converted.notnull().sum() / len(cleaned_data) > 0.80:
                            cleaned_data[col] = numeric_converted
                    except:
                        pass

            # 1. Handle Duplicates based on strategy selection
            if duplicate_strategy == "Remove All Duplicates" and duplicate_count > 0:
                cleaned_data = cleaned_data.drop_duplicates().reset_index(drop=True)

            # 2. Drop constant variance columns
            if len(constant_cols) > 0:
                cleaned_data = cleaned_data.drop(columns=constant_cols)

            # 3. Drop columns with extreme structural missing data (>40%)
            if len(high_missing_cols) > 0:
                cols_to_drop = [c for c in high_missing_cols if c in cleaned_data.columns]
                cleaned_data = cleaned_data.drop(columns=cols_to_drop)

            active_numeric_cols = cleaned_data.select_dtypes(include=np.number).columns

            # 4. Outlier Handling Implementation
            if outlier_strategy != "Keep Outliers Intact" and len(active_numeric_cols) > 0:
                for col in active_numeric_cols:
                    Q1 = cleaned_data[col].quantile(0.25)
                    Q3 = cleaned_data[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR

                    if outlier_strategy == "Cap Outliers (IQR Method)":
                        cleaned_data[col] = np.clip(cleaned_data[col], lower, upper)
                    elif outlier_strategy == "Drop Rows with Outliers":
                        cleaned_data = cleaned_data[(cleaned_data[col] >= lower) & (cleaned_data[col] <= upper)]

            # 5. Missing Values Imputation Handling
            if impute_strategy == "Drop Rows with Missing Values":
                cleaned_data = cleaned_data.dropna()
            else:
                for col in cleaned_data.columns:
                    if cleaned_data[col].isnull().sum() > 0:
                        if col in active_numeric_cols:
                            if "Mean" in impute_strategy:
                                cleaned_data[col] = cleaned_data[col].fillna(cleaned_data[col].mean())
                            elif "Median" in impute_strategy:
                                cleaned_data[col] = cleaned_data[col].fillna(cleaned_data[col].median())
                            elif "Mode" in impute_strategy:
                                cleaned_data[col] = cleaned_data[col].fillna(cleaned_data[col].mode()[0])
                        else:
                            if cleaned_data[col].nunique() > 0:
                                cleaned_data[col] = cleaned_data[col].fillna(cleaned_data[col].mode()[0])
                            else:
                                cleaned_data[col] = cleaned_data[col].fillna("Unknown")

            # 6. Categorical Encoding Implementation Engine
            categorical_cols = cleaned_data.select_dtypes(include=['object', 'category']).columns.tolist()

            if len(categorical_cols) > 0 and encoding_strategy != "Keep Unchanged (Raw Strings)":
                if encoding_strategy == "Label Encoding":
                    for col in categorical_cols:
                        le = LabelEncoder()
                        # Cast as clean strings and strip white spaces to prevent encoding mismatches
                        cleaned_data[col] = le.fit_transform(cleaned_data[col].astype(str).str.strip())

                elif encoding_strategy == "One-Hot Encoding":
                    # Perform get_dummies and convert boolean flags to integers securely
                    cleaned_data = pd.get_dummies(cleaned_data, columns=categorical_cols, drop_first=True, dtype=int)

            st.session_state.cleaned_df = cleaned_data
            st.success(f"🎉 Data cleaning and structural transformation ({encoding_strategy}) complete!")

        # =====================================================
        # POST-CLEAN ML READINESS AUDIT
        # =====================================================
        if st.session_state.cleaned_df is not None:
            st.subheader("🧼 Sanitized Dataset Summary")
            st.dataframe(st.session_state.cleaned_df.head())

            c_df = st.session_state.cleaned_df
            c_rows, c_cols = c_df.shape
            remaining_missing = c_df.isnull().sum().sum()
            remaining_duplicates = c_df.duplicated().sum()

            # Recalculate parameters for cleansed data metrics
            c_total_cells = c_rows * c_cols
            c_missing_pct = (remaining_missing / c_total_cells * 100) if c_total_cells > 0 else 0
            c_duplicate_pct = (remaining_duplicates / c_rows * 100) if c_rows > 0 else 0

            # Recalculate remaining outliers
            c_outlier_count = 0
            c_numeric_cols = c_df.select_dtypes(include=np.number).columns
            for col in c_numeric_cols:
                Q1 = c_df[col].quantile(0.25)
                Q3 = c_df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
                c_outlier_count += len(c_df[(c_df[col] < lower) | (c_df[col] > upper)])

            c_numeric_cells = len(c_df) * len(c_numeric_cols)
            c_outlier_pct = (c_outlier_count / c_numeric_cells * 100) if c_numeric_cells > 0 else 0

            # Recalculate remaining high cardinality
            c_high_cardinality_cols = []
            for col in c_df.select_dtypes(include="object"):
                if c_df[col].nunique() / len(c_df) > 0.80:
                    c_high_cardinality_cols.append(col)

            # Recalculate remaining high correlations
            c_high_corr_pairs = []
            if len(c_numeric_cols) > 1:
                c_corr_matrix = c_df[c_numeric_cols].corr().abs()
                for i in range(len(c_corr_matrix.columns)):
                    for j in range(i):
                        if c_corr_matrix.iloc[i, j] > 0.95:
                            c_high_corr_pairs.append((c_corr_matrix.columns[i], c_corr_matrix.columns[j]))

            # Compute Post-Clean ML Score
            post_ml_score = 100
            post_ml_score -= c_missing_pct * 0.30
            post_ml_score -= c_outlier_pct * 0.20
            post_ml_score -= c_duplicate_pct * 0.15

            # Penalize for remaining raw unencoded string matrices
            text_cols_remaining = c_df.select_dtypes(include=['object', 'category']).columns.tolist()
            if len(text_cols_remaining) > 0:
                post_ml_score -= 20

            if len(c_high_cardinality_cols) > 0:
                post_ml_score -= 10
            if len(c_high_corr_pairs) > 0:
                post_ml_score -= 10

            post_ml_score = round(max(post_ml_score, 0), 2)

            st.info(f"Post-Clean Dimensions — Rows: **{c_rows}** | Columns: **{c_cols}**")

            # Display Post-Clean ML Readiness Metric
            st.metric("Post-Clean ML Readiness Score", f"{post_ml_score}%")
            st.progress(post_ml_score / 100)

            # Audit Reason Log (Why it is not 100%)
            st.write("### 📋 Why is the dataset not 100% ML Ready?")

            deductions = []

            if remaining_missing > 0:
                deductions.append(
                    f"❌ **Remaining Missing Values**: {remaining_missing} missing data points detected ({c_missing_pct:.2f}% of cells). ML algorithms require complete numerical matrices.")
            if c_outlier_count > 0:
                deductions.append(
                    f"❌ **Unresolved Outliers**: {c_outlier_count} outliers remain in numeric metrics ({c_outlier_pct:.2f}% of numeric fields). Extreme values skew calculations.")
            if remaining_duplicates > 0:
                deductions.append(
                    f"❌ **Duplicate Records**: {remaining_duplicates} row repetitions found. This introduces artificial variance bias.")
            if len(c_high_cardinality_cols) > 0:
                deductions.append(
                    f"❌ **High Cardinality**: Features {c_high_cardinality_cols} contain excessive unique entries.")
            if len(c_high_corr_pairs) > 0:
                deductions.append(
                    f"❌ **Multicollinearity**: High correlation detected among pairs: {c_high_corr_pairs}.")

            # Categorical structural warning logic based on selection profile
            if len(text_cols_remaining) > 0:
                deductions.append(
                    f"❌ **Un-encoded Categorical Strings**: Columns {text_cols_remaining} are still strings. Machine learning algorithms operate strictly on numeric formats. **Please re-run the Smart Data Cleanse selecting 'Label Encoding' or 'One-Hot Encoding'.**")

            if len(deductions) == 0 and post_ml_score == 100:
                st.success(
                    "🎉 Perfect Score! The clean dataset is structurally fully operational, mathematically encoded, and completely ready for modeling.")
            else:
                for deduction in deductions:
                    st.markdown(deduction)

    except Exception as e:
        st.error(str(e))