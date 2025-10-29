import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import sys
sys.path.append('..')
from utils.data_loader import load_data, preprocess_data, split_and_scale

# Try to import XGBoost
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    st.warning("⚠️ XGBoost not installed. Run 'pip install xgboost' to use XGBoost classifier.")

st.title("Ensemble Learning")

# Load data
df = load_data()
df_processed, encoders = preprocess_data(df)

# Select target
st.sidebar.header("Configuration")
all_cols = df_processed.columns.tolist()
target_col = st.sidebar.selectbox("Select Target Variable", all_cols)

# Ensemble method selection
ensemble_methods = ["Random Forest", "Gradient Boosting", "AdaBoost", "Voting Classifier"]
if XGBOOST_AVAILABLE:
    ensemble_methods.insert(2, "XGBoost")

ensemble_type = st.sidebar.selectbox(
    "Select Ensemble Method",
    ensemble_methods
)

# Method-specific parameters
if ensemble_type == "Random Forest":
    n_estimators = st.sidebar.slider("Number of Trees", 10, 200, 100)
    max_depth = st.sidebar.slider("Max Depth", 1, 20, 10)
    min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)
elif ensemble_type == "Gradient Boosting":
    n_estimators = st.sidebar.slider("Number of Estimators", 10, 200, 100)
    learning_rate = st.sidebar.slider("Learning Rate", 0.01, 1.0, 0.1)
    max_depth = st.sidebar.slider("Max Depth", 1, 10, 3)
elif ensemble_type == "XGBoost":
    n_estimators = st.sidebar.slider("Number of Estimators", 10, 200, 100)
    learning_rate = st.sidebar.slider("Learning Rate", 0.01, 1.0, 0.1)
    max_depth = st.sidebar.slider("Max Depth", 1, 10, 6)
    subsample = st.sidebar.slider("Subsample", 0.5, 1.0, 0.8)
elif ensemble_type == "AdaBoost":
    n_estimators = st.sidebar.slider("Number of Estimators", 10, 200, 50)
    learning_rate = st.sidebar.slider("Learning Rate", 0.01, 2.0, 1.0)

# Feature selection
available_features = [col for col in all_cols if col != target_col]
selected_features = st.sidebar.multiselect(
    "Select Features",
    available_features,
    default=available_features,
    help="💡 All features selected by default"
)

if len(selected_features) > 0:
    X = df_processed[selected_features]
    y = df_processed[target_col]
    
    test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y, test_size=test_size)
    
    if st.sidebar.button("Train Ensemble Model"):
        with st.spinner("Training ensemble model..."):
            # Train model based on selection
            if ensemble_type == "Random Forest":
                model = RandomForestClassifier(
                    n_estimators=n_estimators, 
                    max_depth=max_depth,
                    min_samples_split=min_samples_split,
                    random_state=42
                )
                model.fit(X_train, y_train)
            elif ensemble_type == "Gradient Boosting":
                model = GradientBoostingClassifier(
                    n_estimators=n_estimators, 
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    random_state=42
                )
                model.fit(X_train, y_train)
            elif ensemble_type == "XGBoost":
                model = xgb.XGBClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    subsample=subsample,
                    random_state=42,
                    eval_metric='logloss'
                )
                # Train with evaluation set to track progress
                model.fit(
                    X_train, y_train,
                    eval_set=[(X_train, y_train), (X_test, y_test)],
                    verbose=False
                )
            elif ensemble_type == "AdaBoost":
                model = AdaBoostClassifier(
                    n_estimators=n_estimators,
                    learning_rate=learning_rate,
                    random_state=42
                )
                model.fit(X_train, y_train)
            else:  # Voting Classifier
                # Create base estimators
                rf = RandomForestClassifier(n_estimators=50, random_state=42)
                gb = GradientBoostingClassifier(n_estimators=50, random_state=42)
                dt = DecisionTreeClassifier(max_depth=5, random_state=42)
                
                model = VotingClassifier(
                    estimators=[('rf', rf), ('gb', gb), ('dt', dt)],
                    voting='soft'
                )
                model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            
            # Store in session state
            st.session_state['ens_trained'] = True
            st.session_state['ens_model'] = model
            st.session_state['ens_y_pred'] = y_pred
            st.session_state['ens_y_test'] = y_test
            st.session_state['ens_X_test'] = X_test
            st.session_state['ens_X_train'] = X_train
            st.session_state['ens_y_train'] = y_train
            st.session_state['ens_type'] = ensemble_type
            st.session_state['ens_features'] = selected_features
    
    # Display results if model is trained
    if st.session_state.get('ens_trained', False):
        model = st.session_state['ens_model']
        y_pred = st.session_state['ens_y_pred']
        y_test = st.session_state['ens_y_test']
        X_train = st.session_state['ens_X_train']
        y_train = st.session_state['ens_y_train']
        ensemble_type = st.session_state['ens_type']
        selected_features = st.session_state['ens_features']
        
        # Metrics
        st.write("### Model Performance")
        
        col1, col2 = st.columns(2)
        train_accuracy = accuracy_score(y_train, model.predict(X_train))
        test_accuracy = accuracy_score(y_test, y_pred)
        
        col1.metric("Training Accuracy", f"{train_accuracy:.4f}")
        col2.metric("Test Accuracy", f"{test_accuracy:.4f}")
        
        # Check for overfitting
        if train_accuracy - test_accuracy > 0.1:
            st.warning("⚠️ Model may be overfitting (training accuracy >> test accuracy)")
        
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
        
        # Feature Importance
        if hasattr(model, 'feature_importances_'):
            st.write("### Feature Importance")
            importance_df = pd.DataFrame({
                'Feature': selected_features,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            # Show top features
            top_n = min(20, len(importance_df))
            
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(importance_df['Feature'][:top_n], importance_df['Importance'][:top_n])
            ax.set_xlabel('Importance')
            ax.set_ylabel('Feature')
            ax.set_title(f'Top {top_n} Feature Importances')
            ax.invert_yaxis()
            st.pyplot(fig)
            
            # Show full table
            with st.expander("📊 View Full Feature Importance Table"):
                st.dataframe(importance_df, use_container_width=True)
        
        # Ensemble-specific visualizations
        if ensemble_type == "Random Forest":
            st.write("### Random Forest Insights")
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Number of Trees", len(model.estimators_))
            with col2:
                # Use n_features_in_ instead of max_features_
                st.metric("Number of Features Used", model.n_features_in_)
            
            # Tree depth distribution
            tree_depths = [tree.get_depth() for tree in model.estimators_]
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(tree_depths, bins=20, edgecolor='black', alpha=0.7)
            ax.set_xlabel('Tree Depth')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Tree Depths in Forest')
            st.pyplot(fig)
            
            # Additional Random Forest stats
            st.write("#### Forest Statistics")
            col1, col2, col3 = st.columns(3)
            with col1:
                avg_depth = np.mean(tree_depths)
                st.metric("Average Tree Depth", f"{avg_depth:.1f}")
            with col2:
                max_tree_depth = np.max(tree_depths)
                st.metric("Max Tree Depth", max_tree_depth)
            with col3:
                min_tree_depth = np.min(tree_depths)
                st.metric("Min Tree Depth", min_tree_depth)
        
        elif ensemble_type == "Gradient Boosting":
            st.write("### Gradient Boosting Insights")
            
            # Learning curve
            fig, ax = plt.subplots(figsize=(10, 6))
            train_scores = []
            test_scores = []
            
            for i, y_pred_stage in enumerate(model.staged_predict(X_train)):
                train_scores.append(accuracy_score(y_train, y_pred_stage))
            
            for i, y_pred_stage in enumerate(model.staged_predict(X_test)):
                test_scores.append(accuracy_score(y_test, y_pred_stage))
            
            ax.plot(range(1, len(train_scores) + 1), train_scores, label='Training Accuracy', marker='o')
            ax.plot(range(1, len(test_scores) + 1), test_scores, label='Test Accuracy', marker='s')
            ax.set_xlabel('Number of Boosting Iterations')
            ax.set_ylabel('Accuracy')
            ax.set_title('Learning Curve')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        
        elif ensemble_type == "XGBoost":
            st.write("### XGBoost Insights")
            
            # Feature importance plot
            if hasattr(model, 'feature_importances_'):
                st.write("#### Feature Importance (Gain)")
                
                fig, ax = plt.subplots(figsize=(10, 8))
                importance_df = pd.DataFrame({
                    'Feature': selected_features,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=True)
                
                top_n = min(20, len(importance_df))
                ax.barh(importance_df['Feature'][-top_n:], importance_df['Importance'][-top_n:])
                ax.set_xlabel('Importance (Gain)')
                ax.set_ylabel('Feature')
                ax.set_title(f'Top {top_n} Features by Importance')
                st.pyplot(fig)
            
            # Training metrics
            try:
                results = model.evals_result()
                
                if results:
                    st.write("#### Training Progress")
                    
                    fig, ax = plt.subplots(figsize=(10, 6))
                    
                    # Extract metrics
                    epochs = range(len(results['validation_0']['logloss']))
                    train_metric = results['validation_0']['logloss']
                    test_metric = results['validation_1']['logloss']
                    
                    ax.plot(epochs, train_metric, label='Training Log Loss', marker='o', markersize=3)
                    ax.plot(epochs, test_metric, label='Test Log Loss', marker='s', markersize=3)
                    ax.set_xlabel('Iteration')
                    ax.set_ylabel('Log Loss')
                    ax.set_title('XGBoost Training Progress')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                    
                    # Show best iteration
                    best_iteration = np.argmin(test_metric)
                    st.info(f"🎯 Best iteration: {best_iteration + 1} with test log loss: {test_metric[best_iteration]:.4f}")
            except Exception as e:
                st.info("Training progress not available (model trained without eval_set)")
            
            # Model parameters
            st.write("#### Model Parameters")
            params_df = pd.DataFrame({
                'Parameter': ['Learning Rate', 'Max Depth', 'Subsample', 'N Estimators'],
                'Value': [model.learning_rate, model.max_depth, model.subsample, model.n_estimators]
            })
            st.dataframe(params_df, use_container_width=True)
        
        elif ensemble_type == "Voting Classifier":
            st.write("### Voting Classifier Insights")
            
            st.info("This ensemble combines predictions from Random Forest, Gradient Boosting, and Decision Tree using soft voting.")
            
            # Individual estimator performance
            st.write("#### Individual Estimator Performance")
            estimator_scores = []
            for name, estimator in model.named_estimators_.items():
                pred = estimator.predict(X_test)
                acc = accuracy_score(y_test, pred)
                estimator_scores.append({'Estimator': name, 'Accuracy': acc})
            
            est_df = pd.DataFrame(estimator_scores)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(est_df['Estimator'], est_df['Accuracy'], alpha=0.7)
            ax.axhline(y=test_accuracy, color='r', linestyle='--', label='Ensemble Accuracy')
            ax.set_xlabel('Estimator')
            ax.set_ylabel('Accuracy')
            ax.set_title('Individual vs Ensemble Performance')
            ax.legend()
            st.pyplot(fig)
            
            st.dataframe(est_df, use_container_width=True)

else:
    st.warning("Please select at least one feature")

# Information section
with st.expander("ℹ️ About Ensemble Learning"):
    st.write("""
    ### What is Ensemble Learning?
    
    Ensemble learning combines multiple models to improve prediction accuracy and robustness.
    
    **Methods Available:**
    
    1. **Random Forest**: Combines multiple decision trees using bagging (bootstrap aggregating)
       - Good for: General classification, handling high-dimensional data
       - Pros: Reduces overfitting, handles missing values well
    
    2. **Gradient Boosting**: Sequentially builds trees, each correcting errors of previous ones
       - Good for: High accuracy, structured data
       - Pros: Often achieves best performance, handles different feature types
    
    3. **XGBoost**: Optimized gradient boosting with regularization
       - Good for: Kaggle competitions, production systems, large datasets
       - Pros: Fast, handles missing values, built-in regularization, feature importance
    
    4. **AdaBoost**: Adaptive boosting that focuses on misclassified samples
       - Good for: Binary classification, combining weak learners
       - Pros: Simple, effective for many problems
    
    5. **Voting Classifier**: Combines predictions from multiple diverse models
       - Good for: Leveraging strengths of different algorithms
       - Pros: Often more robust than individual models
    """)
