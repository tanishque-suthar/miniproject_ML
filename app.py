import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from utils.data_loader import load_data

# Try to import plotly, fallback to matplotlib
try:
    import plotly.express as px
    USE_PLOTLY = True
except ImportError:
    import matplotlib.pyplot as plt
    import seaborn as sns
    USE_PLOTLY = False
    st.warning("⚠️ Plotly not installed. Using matplotlib instead. Run 'pip install plotly' for better visualizations.")

# Page configuration
st.set_page_config(
    page_title="ML Analysis Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Main page
st.markdown('<h1 class="main-header">Machine Learning Analysis Dashboard</h1>', unsafe_allow_html=True)
st.markdown("---")

st.write("""
### Welcome to the ML Analysis Platform

This application provides comprehensive machine learning analysis on your health dataset.

#### Available Analyses:

- **Regression Analysis**: Linear, Multivariate, Polynomial Regression
- **Classification**: SVM, Decision Tree, Ensemble Methods (Random Forest, Gradient Boosting)
- **Clustering**: K-Means, DBSCAN
- **Dimensionality Reduction**: PCA, SVD

#### How to Use:
1. Navigate using the sidebar
2. Select your analysis type
3. Configure parameters
4. View results and visualizations
""")

st.markdown("---")

# Load and display dataset information
try:
    df = load_data()
    
    st.subheader("Dataset Information")
    
    # Overview metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Rows", f"{len(df):,}")
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        st.metric("Numerical", len(df.select_dtypes(include=[np.number]).columns))
    with col4:
        st.metric("Categorical", len(df.select_dtypes(include=['object']).columns))
    with col5:
        missing_cells = df.isnull().sum().sum()
        st.metric("Missing Values", f"{missing_cells:,}")
    
    st.divider()
    
    # Column Details in tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Column Details", "Numerical Summary", "Categorical Summary", "Missing Values"])
    
    with tab1:
        st.write("### Column Information")
        info_df = pd.DataFrame({
            'Column Name': df.columns,
            'Data Type': df.dtypes.astype(str).values,
            'Non-Null': df.count().values,
            'Null': df.isnull().sum().values,
            'Null %': (df.isnull().sum() / len(df) * 100).round(2).astype(str) + '%',
            'Unique Values': [df[col].nunique() for col in df.columns],
            'Memory Usage': [f"{df[col].memory_usage(deep=True) / 1024:.2f} KB" for col in df.columns]
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)
        
        # Total memory usage
        total_memory = df.memory_usage(deep=True).sum() / 1024 / 1024
        st.caption(f"Total Memory Usage: {total_memory:.2f} MB")
    
    with tab2:
        st.write("### Numerical Columns Statistics")
        numerical_cols = df.select_dtypes(include=[np.number])
        if not numerical_cols.empty:
            stats_df = numerical_cols.describe().T
            stats_df['missing'] = df[numerical_cols.columns].isnull().sum()
            stats_df['missing %'] = (stats_df['missing'] / len(df) * 100).round(2)
            st.dataframe(stats_df, use_container_width=True)
            
            # Distribution visualization
            st.write("### Distribution Plots")
            num_cols = numerical_cols.columns.tolist()
            if len(num_cols) > 0:
                selected_col = st.selectbox("Select column to visualize:", num_cols)
                
                col1, col2 = st.columns(2)
                with col1:
                    if USE_PLOTLY:
                        fig_hist = px.histogram(df, x=selected_col, 
                                              title=f"Distribution of {selected_col}",
                                              marginal="box")
                        st.plotly_chart(fig_hist, use_container_width=True)
                    else:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        ax.hist(df[selected_col].dropna(), bins=30, edgecolor='black')
                        ax.set_xlabel(selected_col)
                        ax.set_ylabel('Frequency')
                        ax.set_title(f"Distribution of {selected_col}")
                        st.pyplot(fig)
                
                with col2:
                    if USE_PLOTLY:
                        fig_box = px.box(df, y=selected_col,
                                        title=f"Box Plot of {selected_col}")
                        st.plotly_chart(fig_box, use_container_width=True)
                    else:
                        fig, ax = plt.subplots(figsize=(10, 6))
                        ax.boxplot(df[selected_col].dropna())
                        ax.set_ylabel(selected_col)
                        ax.set_title(f"Box Plot of {selected_col}")
                        st.pyplot(fig)
        else:
            st.info("No numerical columns found in the dataset.")
    
    with tab3:
        st.write("### Categorical Columns Summary")
        categorical_cols = df.select_dtypes(include=['object'])
        if not categorical_cols.empty:
            cat_summary = []
            for col in categorical_cols.columns:
                unique_count = df[col].nunique()
                missing_count = df[col].isnull().sum()
                most_frequent = df[col].mode()[0] if len(df[col].mode()) > 0 else "N/A"
                most_frequent_count = df[col].value_counts().iloc[0] if len(df[col].value_counts()) > 0 else 0
                
                cat_summary.append({
                    'Column Name': col,
                    'Unique Values': unique_count,
                    'Missing': missing_count,
                    'Most Frequent': most_frequent,
                    'Frequency': most_frequent_count
                })
            
            cat_df = pd.DataFrame(cat_summary)
            st.dataframe(cat_df, use_container_width=True, hide_index=True)
            
            # Value counts visualization
            st.write("### Category Distribution")
            selected_cat = st.selectbox("Select categorical column:", categorical_cols.columns.tolist())
            
            value_counts = df[selected_cat].value_counts().head(20)
            
            if USE_PLOTLY:
                fig_bar = px.bar(x=value_counts.index, y=value_counts.values,
                               title=f"Top 20 Values in {selected_cat}",
                               labels={'x': selected_cat, 'y': 'Count'})
                fig_bar.update_layout(showlegend=False)
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.bar(range(len(value_counts)), value_counts.values)
                ax.set_xticks(range(len(value_counts)))
                ax.set_xticklabels(value_counts.index, rotation=45, ha='right')
                ax.set_xlabel(selected_cat)
                ax.set_ylabel('Count')
                ax.set_title(f"Top 20 Values in {selected_cat}")
                plt.tight_layout()
                st.pyplot(fig)
            
            # Show unique values for small cardinality
            if df[selected_cat].nunique() <= 20:
                st.write(f"**All unique values:** {', '.join(df[selected_cat].unique().astype(str))}")
        else:
            st.info("No categorical columns found in the dataset.")
    
    with tab4:
        st.write("### Missing Values Analysis")
        missing_data = pd.DataFrame({
            'Column': df.columns,
            'Missing Count': df.isnull().sum().values,
            'Missing %': (df.isnull().sum() / len(df) * 100).round(2).values
        })
        missing_data = missing_data[missing_data['Missing Count'] > 0].sort_values('Missing Count', ascending=False)
        
        if len(missing_data) > 0:
            st.dataframe(missing_data, use_container_width=True, hide_index=True)
            
            # Visualization
            if USE_PLOTLY:
                fig_missing = px.bar(missing_data, x='Column', y='Missing %',
                                   title="Missing Values by Column",
                                   labels={'Missing %': 'Percentage Missing'})
                st.plotly_chart(fig_missing, use_container_width=True)
            else:
                fig, ax = plt.subplots(figsize=(12, 6))
                ax.bar(range(len(missing_data)), missing_data['Missing %'].values)
                ax.set_xticks(range(len(missing_data)))
                ax.set_xticklabels(missing_data['Column'].values, rotation=45, ha='right')
                ax.set_xlabel('Column')
                ax.set_ylabel('Missing %')
                ax.set_title('Missing Values by Column')
                plt.tight_layout()
                st.pyplot(fig)
        else:
            st.success("No missing values found in the dataset!")
            
        # Missing value patterns
        st.write("### Missing Value Patterns")
        if len(missing_data) > 0:
            # Show which rows have missing values
            rows_with_missing = df.isnull().any(axis=1).sum()
            st.write(f"**Rows with at least one missing value:** {rows_with_missing} ({rows_with_missing/len(df)*100:.2f}%)")
        else:
            st.write("All rows are complete (no missing values).")

except FileNotFoundError:
    st.error("⚠️ Dataset file 'output5k.csv' not found. Please ensure the file is in the project directory.")
except Exception as e:
    st.error(f"⚠️ Error loading dataset: {str(e)}")

st.sidebar.success("Select a page above")

# Footer
st.markdown("---")
st.markdown("**ML Analysis Dashboard** | Built with Streamlit")
