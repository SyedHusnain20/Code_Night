import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set wide layout for better visualization
st.set_page_config(page_title="Data Analysis Dashboard", layout="wide")

# Custom styling (safe and minimal)
st.markdown("""
<style>
/* Main title gradient */
.main-title {
    font-size: 2.3em;
    font-weight: 800;
    background: linear-gradient(90deg, #4A6CF7, #8A2BE2);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    text-align: center;
    margin-bottom: 0.2em;
}
/* Subtitle */
.subtitle {
    text-align: center;
    color: #64748b;
    margin-bottom: 1.2em;
    font-size: 1.05em;
}
/* Buttons */
.stButton > button {
    background-color: #4A6CF7;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 0.4rem 1rem;
}
.stButton > button:hover {
    background-color: #3a5bd8;
}
/* Sidebar spacing */
.sidebar .sidebar-content {
    padding: 1.5rem !important;
}
/* Dataframe full width */
.stDataFrame {
    width: 100% !important;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-title">✨ Data Insights Dashboard</div>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload • Analyze • Visualize • Clean • Export</p>', unsafe_allow_html=True)
st.divider()

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None

# Sidebar
with st.sidebar:
    st.header(" Navigation")
    page = st.sidebar.radio("Go to", [
    "Upload Data",
    "Data Summary",
    "Visualization",
    "Missing Data",
    "AI Suggestions",      # ← ADD THIS
    "Download Report",
    "About"
], key="main_navigation")

def ensure_data_loaded():
    if st.session_state.df is None:
        st.warning("⚠️ Please upload a dataset first.")
        st.stop()

# === UPLOAD DATA ===
if "Upload" in page:
    st.header("📤 Upload Your Dataset")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"], key="uploader")
    if uploaded_file:
        try:
            df = pd.read_csv(uploaded_file)
            if df.empty:
                st.error("❌ Uploaded file is empty.")
            else:
                st.session_state.df = df
                st.success("✅ Dataset loaded successfully!")
                with st.expander("🔍 Dataset Preview", expanded=True):
                    st.dataframe(df.head(), use_container_width=True)
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Rows", df.shape[0])
                with col2:
                    st.metric("Columns", df.shape[1])
                st.subheader("📋 Column Data Types")
                st.dataframe(df.dtypes.to_frame("Type"), use_container_width=True)
        except Exception as e:
            st.error(f"❌ Error reading file: {e}")
    else:
        st.info("👆 Please upload a `.csv` file to begin analysis.")

# === DATA SUMMARY ===
elif "Summary" in page:
    ensure_data_loaded()
    df = st.session_state.df.copy()
    st.header("📈 Data Summary")
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.empty:
        st.warning("⚠️ No numeric columns found for statistical summary.")
    else:
        st.subheader("🔢 Descriptive Statistics")
        summary_data = []
        for col in numeric_df.columns:
            summary_data.append({
                "Column": col,
                "Mean": np.round(numeric_df[col].mean(), 4),
                "Median": np.round(numeric_df[col].median(), 4),
                "Std Dev": np.round(numeric_df[col].std(), 4)
            })
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True)

# === VISUALIZATION ===
elif "Visualization" in page:
    ensure_data_loaded()
    df = st.session_state.df.copy()
    st.header("🎨 Data Visualization")
    plot_type = st.selectbox("Select Plot Type", 
        ["Histogram", "Bar Chart", "Box Plot", "Heatmap", "Scatter Plot", "Pairplot"])
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    
    if plot_type == "Histogram":
        if numeric_cols:
            col = st.selectbox("Select Numeric Column", numeric_cols)
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(df[col].dropna(), bins=20, color='#4A6CF7', alpha=0.8, edgecolor='white')
            ax.set_title(f"Histogram of {col}", fontsize=14)
            st.pyplot(fig)
        else:
            st.warning("⚠️ No numeric columns available.")
    
    elif plot_type == "Bar Chart":
        if categorical_cols:
            col = st.selectbox("Select Categorical Column", categorical_cols)
            fig, ax = plt.subplots(figsize=(8, 4))
            value_counts = df[col].value_counts()
            ax.bar(value_counts.index, value_counts.values, color='#8A2BE2', alpha=0.8)
            ax.set_title(f"Bar Chart of {col}", fontsize=14)
            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig)
        else:
            st.warning("⚠️ No categorical columns available.")
    
    elif plot_type == "Box Plot":
        if numeric_cols:
            col = st.selectbox("Select Numeric Column", numeric_cols)
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(y=df[col], ax=ax, color='#4A6CF7')
            ax.set_title(f"Box Plot of {col}", fontsize=14)
            st.pyplot(fig)
        else:
            st.warning("⚠️ No numeric columns available.")
    
    elif plot_type == "Heatmap":
        if len(numeric_cols) >= 2:
            fig, ax = plt.subplots(figsize=(8, 6))
            corr = df[numeric_cols].corr()
            sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax, linewidths=0.5)
            ax.set_title("Correlation Heatmap", fontsize=14)
            st.pyplot(fig)
        else:
            st.warning("⚠️ Need at least 2 numeric columns.")
    
    elif plot_type == "Scatter Plot":
        if len(numeric_cols) >= 2:
            x_col = st.selectbox("X-axis", numeric_cols)
            y_col = st.selectbox("Y-axis", [c for c in numeric_cols if c != x_col] or numeric_cols)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(df[x_col], df[y_col], alpha=0.7, color='#4A6CF7')
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(f"{x_col} vs {y_col}", fontsize=14)
            st.pyplot(fig)
        else:
            st.warning("⚠️ Need at least 2 numeric columns.")
    
    elif plot_type == "Pairplot":
        if 2 <= len(numeric_cols) <= 5:
            with st.spinner("Generating pairplot..."):
                fig = sns.pairplot(df[numeric_cols].dropna())
                st.pyplot(fig)
        elif len(numeric_cols) > 5:
            st.warning("💡 Too many numeric columns (>5). Showing first 5.")
            fig = sns.pairplot(df[numeric_cols[:5]].dropna())
            st.pyplot(fig)
        else:
            st.warning("⚠️ Need 2–5 numeric columns.")

# === MISSING DATA ===
elif "Missing" in page:
    ensure_data_loaded()
    df = st.session_state.df.copy()
    st.header("❓ Missing Data Analysis")
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing Count': missing,
        'Missing %': np.round(missing_pct, 2)
    })
    st.subheader("📊 Missing Values per Column")
    st.dataframe(missing_df, use_container_width=True)
    st.subheader("🎨 Missing Data Heatmap")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.heatmap(df.isnull(), cbar=True, yticklabels=False, ax=ax)
    ax.set_title("Missing Data Visualization")
    st.pyplot(fig)
    st.subheader("🛠️ Handle Missing Data")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Drop Rows with Missing Values"):
            st.session_state.df = st.session_state.df.dropna()
            st.success("✅ Rows with missing values dropped!")
            st.rerun()
    with col2:
        if st.button("🔄 Fill Missing Numeric Values with Mean"):
            numeric_cols = st.session_state.df.select_dtypes(include=np.number).columns
            if len(numeric_cols) == 0:
                st.warning("⚠️ No numeric columns to fill.")
            else:
                st.session_state.df[numeric_cols] = st.session_state.df[numeric_cols].fillna(
                    st.session_state.df[numeric_cols].mean()
                )
                st.success("✅ Missing numeric values filled with mean!")
                st.rerun()

# === AI SUGGESTIONS TAB ===
if page == "AI Suggestions":
    ensure_data_loaded()
    df = st.session_state.df.copy()
    st.header("🧠 AI-Powered Data Insights")
    st.write("Automated recommendations based on statistical analysis of your dataset.")
    st.divider()

    suggestions = []

    # 1. Missing Data Analysis
    total_cells = df.shape[0] * df.shape[1]
    total_missing = df.isnull().sum().sum()
    if total_missing > 0:
        missing_pct = (total_missing / total_cells) * 100
        if missing_pct > 30:
            suggestions.append("⚠️ **High missing data**: Over 30% of your dataset is missing. Consider collecting better data or using advanced imputation techniques.")
        elif missing_pct > 10:
            suggestions.append("ℹ️ **Moderate missing data**: About {:.1f}% of values are missing. Filling with mean/median may introduce bias—proceed with caution.".format(missing_pct))
        else:
            suggestions.append("✅ **Low missing data**: Only {:.1f}% missing. Safe to fill with mean/median for numeric columns.".format(missing_pct))
    else:
        suggestions.append("✅ **No missing values**: Your dataset is complete—great for analysis!")

    # 2. Column Type & Structure
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    
    suggestions.append(f"📊 **Dataset structure**: {len(numeric_cols)} numeric and {len(categorical_cols)} categorical columns.")

    # 3. Skewness Detection (for numeric columns)
    if numeric_cols:
        skewed_cols = []
        for col in numeric_cols:
            data = df[col].dropna()
            if len(data) > 10:
                skew_val = float(data.skew())
                if skew_val > 2:
                    skewed_cols.append(f"`{col}` (right-skewed)")
                elif skew_val < -2:
                    skewed_cols.append(f"`{col}` (left-skewed)")
        if skewed_cols:
            suggestions.append("📈 **Skewed distributions detected**: Columns {} may benefit from log transformation or using median instead of mean.".format(", ".join(skewed_cols)))

    # 4. Low Variance / Constant Columns
    low_info_cols = []
    for col in numeric_cols:
        if df[col].nunique() == 1:
            low_info_cols.append(f"`{col}`")
    for col in categorical_cols:
        if df[col].nunique() == 1:
            low_info_cols.append(f"`{col}`")
    if low_info_cols:
        suggestions.append("📉 **Low-information columns**: {} are constant. Consider removing them to reduce noise.".format(", ".join(low_info_cols)))

    # 5. Correlation Insights
    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr()
        high_corr_pairs = []
        for i in range(len(corr.columns)):
            for j in range(i + 1, len(corr.columns)):
                val = corr.iloc[i, j]
                if abs(val) > 0.8:
                    high_corr_pairs.append(f"`{corr.columns[i]}` & `{corr.columns[j]}` (r = {val:.2f})")
        if high_corr_pairs:
            suggestions.append("🔗 **Strong correlations found**: {} — avoid using both in regression models to prevent multicollinearity.".format(", ".join(high_corr_pairs)))

    # 6. Smart Plot Recommendations (based on data structure)
    plot_tips = []
    if len(numeric_cols) >= 2 and len(categorical_cols) >= 1:
        plot_tips.append("🎨 **Best plot**: Use a **Box Plot** to compare numeric distributions across categories (e.g., Income by Department).")
    elif len(numeric_cols) >= 2:
        plot_tips.append("🎨 **Best plot**: Use a **Scatter Plot** or **Heatmap** to explore relationships between numeric variables (e.g., Height vs Weight).")
    elif len(categorical_cols) >= 1:
        plot_tips.append("🎨 **Best plot**: Use a **Bar Chart** to visualize category frequencies (e.g., Sales by Region).")
    elif len(numeric_cols) == 1:
        plot_tips.append("🎨 **Best plot**: Use a **Histogram** to understand the distribution of your single numeric variable.")
    
    if plot_tips:
        suggestions.extend(plot_tips)

    # Display all suggestions
    for i, suggestion in enumerate(suggestions, 1):
        st.markdown(f"{suggestion}")
    
    st.markdown("""
    > 💡 *These insights are generated using statistical rules and data science best practices — simulating an AI data analyst.*
    """)

# === DOWNLOAD REPORT ===
elif "Download" in page:
    ensure_data_loaded()
    df = st.session_state.df.copy()
    st.header("📥 Download Summary Report")
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.empty:
        st.warning("⚠️ No numeric columns to generate report.")
    else:
        report_data = []
        for col in numeric_df.columns:
            report_data.append({
                "Column": col,
                "Mean": np.round(numeric_df[col].mean(), 4),
                "Median": np.round(numeric_df[col].median(), 4),
                "Std Dev": np.round(numeric_df[col].std(), 4),
                "Missing %": np.round((df[col].isnull().sum() / len(df)) * 100, 2)
            })
        report_df = pd.DataFrame(report_data)
        csv = report_df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV Report",
            data=csv,
            file_name="data_summary_report.csv",
            mime="text/csv",
            key="download-report"
        )
        st.subheader("📄 Report Preview")
        st.dataframe(report_df, use_container_width=True)

# === ABOUT ===
elif "About" in page:
    st.header("ℹ️ About This Dashboard")
    st.markdown("""
    This **Data Analysis and Visualization Dashboard** was developed as a Python mini-project for **Code Night**.
    
    ### ✨ Features
    - Upload and preview any CSV dataset
    - Compute descriptive statistics (mean, median, std)
    - Interactive visualizations (6 plot types)
    - Missing data detection and cleaning
    - Exportable summary report
    
    ### 🛠️ Built With
    - **Streamlit**: Interactive UI
    - **Pandas & NumPy**: Data processing
    - **Matplotlib & Seaborn**: Visualizations
    
    ### 👤 Developer
    **Husnain** – Designed to demonstrate real-world data analytics workflow.
    """)