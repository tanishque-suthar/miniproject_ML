import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
import sys
sys.path.append('..')
from utils.data_loader import load_data, preprocess_data

st.title("Dimensionality Reduction")

# Load data
df = load_data()
df_processed, _ = preprocess_data(df)

st.sidebar.header("Configuration")

# Feature selection
numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()

# Add feature recommendation
with st.expander("Feature Selection Guide", expanded=False):
    st.write("### Recommended Features for Dimensionality Reduction")
    st.write("""
    **For PCA/SVD, choose features that:**
    1. Are numeric and continuous
    2. Have meaningful variance
    3. Are on similar scales (handled by standardization)
    
    **Tip:** For dimensionality reduction, you can often include all numeric features.
    The algorithm will identify the most important patterns.
    """)
    
    if st.button("✨ Use All Numeric Features"):
        st.session_state['dr_features'] = numeric_cols
        st.rerun()

method = st.sidebar.selectbox("Select Method", ["PCA", "SVD"])

default_features = st.session_state.get('dr_features', numeric_cols[:10] if len(numeric_cols) >= 10 else numeric_cols)

selected_features = st.sidebar.multiselect(
    "Select Features",
    numeric_cols,
    default=default_features,
    help="💡 Click 'Feature Selection Guide' for recommendations"
)

if len(selected_features) >= 2:
    X = df_processed[selected_features]
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    n_components = st.sidebar.slider("Number of Components", 2, min(10, len(selected_features)), 2)
    
    if st.sidebar.button("Apply Dimensionality Reduction"):
        with st.spinner("Applying dimensionality reduction..."):
            if method == "PCA":
                model = PCA(n_components=n_components)
            else:  # SVD
                model = TruncatedSVD(n_components=n_components)
            
            X_transformed = model.fit_transform(X_scaled)
            
            # Explained variance
            st.write("### Explained Variance")
            if hasattr(model, 'explained_variance_ratio_'):
                var_ratio = model.explained_variance_ratio_
                cum_var_ratio = np.cumsum(var_ratio)
                
                col1, col2 = st.columns(2)
                col1.metric("Total Variance Explained", f"{cum_var_ratio[-1]:.2%}")
                
                # Variance plot
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                
                axes[0].bar(range(1, len(var_ratio) + 1), var_ratio)
                axes[0].set_xlabel('Component')
                axes[0].set_ylabel('Explained Variance Ratio')
                axes[0].set_title('Variance by Component')
                
                axes[1].plot(range(1, len(cum_var_ratio) + 1), cum_var_ratio, 'bo-')
                axes[1].set_xlabel('Number of Components')
                axes[1].set_ylabel('Cumulative Explained Variance')
                axes[1].set_title('Cumulative Explained Variance')
                axes[1].grid(True)
                
                st.pyplot(fig)
            
            # 2D Visualization
            if n_components >= 2:
                st.write("### 2D Projection")
                fig, ax = plt.subplots(figsize=(10, 8))
                scatter = ax.scatter(X_transformed[:, 0], X_transformed[:, 1], alpha=0.6, c=range(len(X_transformed)), cmap='viridis')
                ax.set_xlabel(f'Component 1')
                ax.set_ylabel(f'Component 2')
                ax.set_title(f'{method} - First Two Components')
                plt.colorbar(scatter, ax=ax)
                st.pyplot(fig)
            
            # 3D Visualization
            if n_components >= 3:
                st.write("### 3D Projection")
                from mpl_toolkits.mplot3d import Axes3D
                fig = plt.figure(figsize=(10, 8))
                ax = fig.add_subplot(111, projection='3d')
                scatter = ax.scatter(X_transformed[:, 0], X_transformed[:, 1], X_transformed[:, 2], 
                                   c=range(len(X_transformed)), cmap='viridis', alpha=0.6)
                ax.set_xlabel('Component 1')
                ax.set_ylabel('Component 2')
                ax.set_zlabel('Component 3')
                ax.set_title(f'{method} - First Three Components')
                plt.colorbar(scatter, ax=ax)
                st.pyplot(fig)
            
            # Component loadings (for PCA)
            if method == "PCA":
                st.write("### Component Loadings")
                loadings = pd.DataFrame(
                    model.components_.T,
                    columns=[f'PC{i+1}' for i in range(n_components)],
                    index=selected_features
                )
                
                fig, ax = plt.subplots(figsize=(12, 8))
                sns.heatmap(loadings, annot=True, cmap='coolwarm', center=0, ax=ax, fmt='.2f')
                ax.set_title('PCA Component Loadings')
                st.pyplot(fig)
                
                st.dataframe(loadings)
            
            # Download transformed data
            st.write("### Download Transformed Data")
            transformed_df = pd.DataFrame(
                X_transformed,
                columns=[f'Component_{i+1}' for i in range(n_components)]
            )
            csv = transformed_df.to_csv(index=False)
            st.download_button(
                label="Download CSV",
                data=csv,
                file_name=f'{method.lower()}_transformed_data.csv',
                mime='text/csv'
            )
else:
    st.warning("Please select at least 2 features")
