import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import sys
sys.path.append('..')
from utils.data_loader import load_data, preprocess_data

st.title("Clustering Analysis")

# Load data
df = load_data()
df_processed, _ = preprocess_data(df)

st.sidebar.header("Configuration")

# Feature selection helper
numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()

# Add feature recommendation section
with st.expander("Feature Selection Guide", expanded=False):
    st.write("### How to Choose Features for Clustering?")
    st.write("""
    **Good features for clustering should:**
    1. Have high variance (more information)
    2. Be less correlated with each other (unique information)
    3. Be relevant to your clustering objective
    
    **Below are recommended features based on statistical analysis:**
    """)
    
    # Calculate feature statistics
    scaler_temp = StandardScaler()
    X_temp = scaler_temp.fit_transform(df_processed[numeric_cols])
    
    # Variance analysis
    variances = np.var(X_temp, axis=0)
    variance_df = pd.DataFrame({
        'Feature': numeric_cols,
        'Variance': variances
    }).sort_values('Variance', ascending=False)
    
    st.write("#### 1 Features by Variance (High variance = More information)")
    st.dataframe(variance_df.head(10), use_container_width=True)
    
    # Correlation analysis
    corr_matrix = df_processed[numeric_cols].corr().abs()
    
    # Find features with low average correlation (more unique)
    avg_corr = corr_matrix.mean().sort_values()
    avg_corr_df = pd.DataFrame({
        'Feature': avg_corr.index,
        'Avg Correlation': avg_corr.values
    })
    
    st.write("#### 2 Features by Independence (Low correlation = More unique)")
    st.dataframe(avg_corr_df.head(10), use_container_width=True)
    
    # Combined recommendation
    st.write("#### Recommended Features (High variance + Low correlation)")
    
    # Normalize scores
    variance_scores = (variance_df.set_index('Feature')['Variance'] - variance_df['Variance'].min()) / (variance_df['Variance'].max() - variance_df['Variance'].min())
    independence_scores = 1 - ((avg_corr_df.set_index('Feature')['Avg Correlation'] - avg_corr_df['Avg Correlation'].min()) / (avg_corr_df['Avg Correlation'].max() - avg_corr_df['Avg Correlation'].min()))
    
    combined_scores = (variance_scores + independence_scores) / 2
    recommended_features = combined_scores.sort_values(ascending=False).head(10)
    
    rec_df = pd.DataFrame({
        'Feature': recommended_features.index,
        'Score': recommended_features.values
    })
    st.dataframe(rec_df, use_container_width=True)
    
    if st.button("✨ Use Recommended Features"):
        st.session_state['recommended_features'] = recommended_features.head(5).index.tolist()
        st.rerun()

clustering_type = st.sidebar.selectbox("Select Clustering Algorithm", ["K-Means", "DBSCAN"])

# Feature selection
default_features = st.session_state.get('recommended_features', numeric_cols[:5] if len(numeric_cols) >= 5 else numeric_cols)

selected_features = st.sidebar.multiselect(
    "Select Features",
    numeric_cols,
    default=default_features,
    help="Click 'Feature Selection Guide' above for recommendations"
)

# Algorithm-specific parameters (before the button)
if clustering_type == "K-Means":
    n_clusters = st.sidebar.slider("Number of Clusters", 2, 10, 3)
else:  # DBSCAN
    eps = st.sidebar.slider("Eps", 0.1, 5.0, 0.5)
    min_samples = st.sidebar.slider("Min Samples", 2, 20, 5)

if len(selected_features) >= 2:
    X = df_processed[selected_features]
    
    # Standardize
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if st.sidebar.button("Perform Clustering"):
        with st.spinner("Performing clustering..."):
            if clustering_type == "K-Means":
                model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            else:  # DBSCAN
                model = DBSCAN(eps=eps, min_samples=min_samples)
            
            labels = model.fit_predict(X_scaled)
            
            # Store in session state
            st.session_state['cluster_trained'] = True
            st.session_state['cluster_labels'] = labels
            st.session_state['cluster_X_scaled'] = X_scaled
            st.session_state['cluster_type'] = clustering_type
            st.session_state['cluster_features'] = selected_features
    
    # Display results if clustering is performed
    if st.session_state.get('cluster_trained', False):
        labels = st.session_state['cluster_labels']
        X_scaled = st.session_state['cluster_X_scaled']
        clustering_type = st.session_state['cluster_type']
        selected_features = st.session_state['cluster_features']
        
        # Metrics
        st.write("### Clustering Metrics")
        col1, col2 = st.columns(2)
        
        if len(set(labels)) > 1:
            silhouette = silhouette_score(X_scaled, labels)
            davies_bouldin = davies_bouldin_score(X_scaled, labels)
            col1.metric("Silhouette Score", f"{silhouette:.4f}")
            col2.metric("Davies-Bouldin Index", f"{davies_bouldin:.4f}")
        
        unique_labels = len(set(labels))
        st.metric("Number of Clusters Found", unique_labels)
        
        # PCA for visualization
        st.write("### Cluster Visualization (PCA)")
        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', alpha=0.6)
        ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        ax.set_title('Clusters in PCA Space')
        plt.colorbar(scatter, ax=ax, label='Cluster')
        st.pyplot(fig)
        
        # Cluster distribution
        st.write("### Cluster Distribution")
        cluster_counts = pd.Series(labels).value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(cluster_counts.index, cluster_counts.values)
        ax.set_xlabel('Cluster')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of Samples Across Clusters')
        st.pyplot(fig)
        
        # Elbow method for K-Means
        if clustering_type == "K-Means":
            st.write("### Elbow Method")
            inertias = []
            K_range = range(2, 11)
            for k in K_range:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans.fit(X_scaled)
                inertias.append(kmeans.inertia_)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(K_range, inertias, 'bo-')
            ax.set_xlabel('Number of Clusters')
            ax.set_ylabel('Inertia')
            ax.set_title('Elbow Method For Optimal K')
            ax.grid(True)
            st.pyplot(fig)
else:
    st.warning("Please select at least 2 features for clustering")
