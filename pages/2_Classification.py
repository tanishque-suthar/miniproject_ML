import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.decomposition import PCA
import sys
sys.path.append('..')
from utils.data_loader import load_data, preprocess_data, split_and_scale

st.title("Classification Analysis")

# Load data
df = load_data()
df_processed, encoders = preprocess_data(df)

# Select target
st.sidebar.header("Configuration")
all_cols = df_processed.columns.tolist()
target_col = st.sidebar.selectbox("Select Target Variable", all_cols)

# Classifier selection
classifier_type = st.sidebar.selectbox(
    "Select Classifier",
    ["SVM", "Decision Tree"]
)

# Classifier-specific parameters (before training button)
if classifier_type == "SVM":
    kernel = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly"])
    C = st.sidebar.slider("C", 0.1, 10.0, 1.0)
elif classifier_type == "Decision Tree":
    max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
    min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)

# Feature selection
available_features = [col for col in all_cols if col != target_col]
selected_features = st.sidebar.multiselect(
    "Select Features",
    available_features,
    default=available_features  # Select all features by default
)

if len(selected_features) > 0:
    X = df_processed[selected_features]
    y = df_processed[target_col]
    
    test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y, test_size=test_size)
    
    if st.sidebar.button("Train Classifier"):
        with st.spinner("Training classifier..."):
            # Train model based on selection
            if classifier_type == "SVM":
                model = SVC(kernel=kernel, C=C)
            elif classifier_type == "Decision Tree":
                model = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=42)
            
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Store in session state
            st.session_state['clf_trained'] = True
            st.session_state['clf_model'] = model
            st.session_state['clf_y_pred'] = y_pred
            st.session_state['clf_y_test'] = y_test
            st.session_state['clf_X_test'] = X_test
            st.session_state['clf_type'] = classifier_type
            st.session_state['clf_features'] = selected_features
            st.session_state['clf_target'] = target_col
    
    # Display results if model is trained
    if st.session_state.get('clf_trained', False):
        model = st.session_state['clf_model']
        y_pred = st.session_state['clf_y_pred']
        y_test = st.session_state['clf_y_test']
        X_test = st.session_state['clf_X_test']
        classifier_type = st.session_state['clf_type']
        selected_features = st.session_state['clf_features']
        
        # Metrics
        st.write("### Model Performance")
        accuracy = accuracy_score(y_test, y_pred)
        st.metric("Accuracy", f"{accuracy:.4f}")
        
        # Confusion Matrix
        st.write("### Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
        
        # Classification Report
        st.write("### Classification Report")
        report = classification_report(y_test, y_pred, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose())
        
        # SVM Decision Boundary Visualization
        if classifier_type == "SVM":
            st.write("### SVM Decision Boundary")
            
            if len(selected_features) == 2:
                # Use actual 2D features
                X_train_2d = X_train
                X_test_2d = X_test
                feature_1, feature_2 = selected_features[0], selected_features[1]
            else:
                # Use PCA to reduce to 2D
                st.info("Using PCA to reduce features to 2D for visualization")
                pca = PCA(n_components=2)
                X_train_2d = pca.fit_transform(X_train)
                X_test_2d = pca.transform(X_test)
                feature_1, feature_2 = "PC1", "PC2"
                
                # Train a new SVM on 2D data for visualization
                if classifier_type == "SVM":
                    svm_2d = SVC(kernel=kernel, C=C)
                    svm_2d.fit(X_train_2d, y_train)
                    model_2d = svm_2d
                else:
                    model_2d = model
            
            # Create mesh
            h = 0.02  # step size in mesh
            x_min, x_max = X_test_2d[:, 0].min() - 1, X_test_2d[:, 0].max() + 1
            y_min, y_max = X_test_2d[:, 1].min() - 1, X_test_2d[:, 1].max() + 1
            xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                                np.arange(y_min, y_max, h))
            
            # Predict on mesh
            if len(selected_features) == 2:
                Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
            else:
                Z = model_2d.predict(np.c_[xx.ravel(), yy.ravel()])
            Z = Z.reshape(xx.shape)
            
            # Plot decision boundary
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Plot decision boundary
            contour = ax.contourf(xx, yy, Z, alpha=0.4, cmap='RdYlBu')
            
            # Plot test points
            scatter = ax.scatter(X_test_2d[:, 0], X_test_2d[:, 1], 
                               c=y_test, cmap='RdYlBu', 
                               edgecolors='black', s=50, alpha=0.8)
            
            # Plot support vectors if available
            if len(selected_features) == 2 and hasattr(model, 'support_vectors_'):
                ax.scatter(model.support_vectors_[:, 0], 
                          model.support_vectors_[:, 1],
                          s=200, linewidth=1, facecolors='none', 
                          edgecolors='k', label='Support Vectors')
            
            ax.set_xlabel(feature_1, fontsize=12)
            ax.set_ylabel(feature_2, fontsize=12)
            ax.set_title('SVM Decision Boundary', fontsize=14)
            ax.legend()
            plt.colorbar(scatter, ax=ax, label='Class')
            
            st.pyplot(fig)
            
            if len(selected_features) == 2:
                st.info(f"💡 Decision boundary shown for {feature_1} and {feature_2}. " +
                       "Black circles indicate support vectors.")
            else:
                st.info(f"💡 Decision boundary visualized using PCA-reduced features. " +
                       f"Original {len(selected_features)} features reduced to 2D.")
        
        # Decision Tree Visualization
        if classifier_type == "Decision Tree":
            st.write("### Decision Tree Visualization")
            fig, ax = plt.subplots(figsize=(20, 10))
            plot_tree(model, feature_names=selected_features, filled=True, ax=ax, max_depth=3)
            st.pyplot(fig)
            
            # Tree statistics
            st.write("### Tree Statistics")
            col1, col2, col3 = st.columns(3)
            col1.metric("Tree Depth", model.get_depth())
            col2.metric("Number of Leaves", model.get_n_leaves())
            col3.metric("Number of Features Used", model.n_features_in_)

else:
    st.warning("Please select at least one feature")

# Information section
with st.expander("ℹ️ About Classification Algorithms"):
    st.write("""
    ### Classification Methods Available:
    
    1. **SVM (Support Vector Machine)**: Finds optimal hyperplane to separate classes
       - Good for: Binary/multi-class classification, high-dimensional data
       - Kernels: Linear (simple boundaries), RBF (complex boundaries), Polynomial
    
    2. **Decision Tree**: Creates tree-like decision rules
       - Good for: Interpretable models, handling mixed data types
       - Pros: Easy to visualize and understand
    
    💡 **Tip**: For ensemble methods (Random Forest, Gradient Boosting), check the "Ensemble Learning" page!
    """)
