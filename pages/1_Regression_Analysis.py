import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import plotly.graph_objects as go
import sys
sys.path.append('..')
from utils.data_loader import load_data, preprocess_data, prepare_features_target, split_and_scale

st.title("Regression Analysis")

# Load data
df = load_data()
st.write("### Dataset Preview")
st.dataframe(df.head())

# Preprocessing
df_processed, _ = preprocess_data(df)

# Select target variable
st.sidebar.header("Configuration")
numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
target_col = st.sidebar.selectbox("Select Target Variable", numeric_cols)

# Select regression type
reg_type = st.sidebar.selectbox(
    "Select Regression Type",
    ["Linear Regression", "Polynomial Regression"]
)

# Polynomial degree selection (if applicable)
if reg_type == "Polynomial Regression":
    degree = st.sidebar.slider("Polynomial Degree", 2, 5, 2)

# Feature selection
available_features = [col for col in numeric_cols if col != target_col]
selected_features = st.sidebar.multiselect(
    "Select Features",
    available_features,
    default=available_features  # Select all features by default
)

if len(selected_features) > 0:
    # Prepare data
    X = df_processed[selected_features]
    y = df_processed[target_col]
    
    # Split and scale
    test_size = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2)
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y, test_size=test_size)
    
    # Train model
    if st.sidebar.button("Train Model"):
        with st.spinner("Training model..."):
            if reg_type == "Polynomial Regression":
                poly = PolynomialFeatures(degree=degree)
                X_train_poly = poly.fit_transform(X_train)
                X_test_poly = poly.transform(X_test)
                model = LinearRegression()
                model.fit(X_train_poly, y_train)
                y_pred = model.predict(X_test_poly)
                
                # Store in session state
                st.session_state['model_trained'] = True
                st.session_state['model'] = model
                st.session_state['poly'] = poly
                st.session_state['degree'] = degree
                st.session_state['y_pred'] = y_pred
                st.session_state['y_test'] = y_test
                st.session_state['X_test'] = X_test
                st.session_state['reg_type'] = reg_type
                st.session_state['selected_features'] = selected_features
                st.session_state['target_col'] = target_col
            else:  # Linear Regression
                model = LinearRegression()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                # Store in session state
                st.session_state['model_trained'] = True
                st.session_state['model'] = model
                st.session_state['y_pred'] = y_pred
                st.session_state['y_test'] = y_test
                st.session_state['X_test'] = X_test
                st.session_state['reg_type'] = reg_type
                st.session_state['selected_features'] = selected_features
                st.session_state['target_col'] = target_col
    
    # Display results if model is trained
    if st.session_state.get('model_trained', False):
        model = st.session_state['model']
        y_pred = st.session_state['y_pred']
        y_test = st.session_state['y_test']
        X_test = st.session_state['X_test']
        reg_type = st.session_state['reg_type']
        selected_features = st.session_state['selected_features']
        target_col = st.session_state['target_col']
        
        # Metrics
        st.write("### Model Performance")
        
        # Show polynomial degree if applicable
        if reg_type == "Polynomial Regression" and 'degree' in st.session_state:
            st.info(f"**Polynomial Degree Used:** {st.session_state['degree']}")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("R² Score", f"{r2_score(y_test, y_pred):.4f}")
        col2.metric("RMSE", f"{np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
        col3.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.4f}")
        
        # Visualizations
        st.write("### Visualizations")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Actual vs Predicted
        axes[0].scatter(y_test, y_pred, alpha=0.5)
        axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        axes[0].set_xlabel("Actual Values")
        axes[0].set_ylabel("Predicted Values")
        axes[0].set_title("Actual vs Predicted")
        
        # Residuals
        residuals = y_test - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5)
        axes[1].axhline(y=0, color='r', linestyle='--')
        axes[1].set_xlabel("Predicted Values")
        axes[1].set_ylabel("Residuals")
        axes[1].set_title("Residual Plot")
        
        st.pyplot(fig)
        
        # 3D Visualization for Polynomial/Multivariate Regression (2+ features)
        if len(selected_features) >= 2 and reg_type == "Polynomial Regression":
            st.write("### 3D Interactive Visualization (Multivariate Polynomial Regression)")
            
            poly = st.session_state['poly']
            
            # Select two features for 3D plot (outside of any callback)
            col1, col2 = st.columns(2)
            with col1:
                feature_1 = st.selectbox("Select Feature 1 (X-axis):", selected_features, key='feat1')
            with col2:
                remaining_features = [f for f in selected_features if f != feature_1]
                feature_2 = st.selectbox("Select Feature 2 (Y-axis):", remaining_features, key='feat2')
            
            # Get indices of selected features
            feat1_idx = selected_features.index(feature_1)
            feat2_idx = selected_features.index(feature_2)
            
            # Create mesh for regression surface
            x1_range = np.linspace(X_test[:, feat1_idx].min(), X_test[:, feat1_idx].max(), 30)
            x2_range = np.linspace(X_test[:, feat2_idx].min(), X_test[:, feat2_idx].max(), 30)
            x1_mesh, x2_mesh = np.meshgrid(x1_range, x2_range)
            
            # Prepare mesh data for prediction
            mesh_points = []
            for i in range(len(x1_range)):
                for j in range(len(x2_range)):
                    point = np.zeros(len(selected_features))
                    point[feat1_idx] = x1_range[i]
                    point[feat2_idx] = x2_range[j]
                    # Set other features to their mean
                    for k in range(len(selected_features)):
                        if k != feat1_idx and k != feat2_idx:
                            point[k] = X_test[:, k].mean()
                    mesh_points.append(point)
            
            mesh_data = np.array(mesh_points)
            mesh_data_poly = poly.transform(mesh_data)
            y_mesh = model.predict(mesh_data_poly).reshape(x1_mesh.shape)
            
            # Create interactive Plotly 3D plot
            fig_3d = go.Figure()
            
            # Add regression surface
            fig_3d.add_trace(go.Surface(
                x=x1_mesh,
                y=x2_mesh,
                z=y_mesh,
                colorscale='Viridis',
                opacity=0.7,
                name='Regression Surface',
                showscale=True,
                colorbar=dict(title='Predicted Value')
            ))
            
            # Add actual data points
            fig_3d.add_trace(go.Scatter3d(
                x=X_test[:, feat1_idx],
                y=X_test[:, feat2_idx],
                z=y_test,
                mode='markers',
                marker=dict(
                    size=5,
                    color='blue',
                    symbol='circle',
                    opacity=0.8
                ),
                name='Actual Values'
            ))
            
            # Add predicted data points
            fig_3d.add_trace(go.Scatter3d(
                x=X_test[:, feat1_idx],
                y=X_test[:, feat2_idx],
                z=y_pred,
                mode='markers',
                marker=dict(
                    size=5,
                    color='red',
                    symbol='diamond',
                    opacity=0.8
                ),
                name='Predicted Values'
            ))
            
            # Update layout
            fig_3d.update_layout(
                title=f'Interactive 3D Polynomial Regression: {target_col} vs {feature_1} and {feature_2}',
                scene=dict(
                    xaxis_title=feature_1,
                    yaxis_title=feature_2,
                    zaxis_title=target_col,
                    camera=dict(
                        eye=dict(x=1.5, y=1.5, z=1.3)
                    )
                ),
                width=900,
                height=700,
                showlegend=True
            )
            
            st.plotly_chart(fig_3d, use_container_width=True)
            
            # Add interactive instructions
            if len(selected_features) == 2:
                st.info("🎯 **Interactive Controls:** Click and drag to rotate | Scroll to zoom | Double-click to reset view\n\n" +
                       "💡 The surface shows the polynomial regression relationship between the features and target.")
            else:
                st.info(f"🎯 **Interactive Controls:** Click and drag to rotate | Scroll to zoom | Double-click to reset view\n\n" +
                       f"💡 Displaying {feature_1} and {feature_2}. Other {len(selected_features) - 2} feature(s) held at mean values.")
        
        # Feature importance (for linear models)
        if reg_type == "Linear Regression":
            st.write("### Feature Coefficients")
            coef_df = pd.DataFrame({
                'Feature': selected_features,
                'Coefficient': model.coef_
            }).sort_values('Coefficient', key=abs, ascending=False)
            
            fig_coef, ax = plt.subplots(figsize=(10, 6))
            ax.barh(coef_df['Feature'], coef_df['Coefficient'])
            ax.set_xlabel('Coefficient Value')
            ax.set_title('Feature Importance')
            st.pyplot(fig_coef)

else:
    st.warning("Please select at least one feature")
