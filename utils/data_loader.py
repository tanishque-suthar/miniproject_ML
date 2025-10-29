import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import streamlit as st

@st.cache_data
def load_data(file_path='output5k.csv'):
    """Load the dataset"""
    df = pd.read_csv(file_path)
    return df

def preprocess_data(df, target_column=None, encode_categorical=True):
    """Preprocess the dataset"""
    df_processed = df.copy()
    
    # Separate numeric and categorical columns
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
    
    if encode_categorical:
        # Encode categorical variables
        le = LabelEncoder()
        encoders = {}
        for col in categorical_cols:
            df_processed[col] = df_processed[col].fillna('Unknown')
            encoders[col] = LabelEncoder()
            df_processed[col] = encoders[col].fit_transform(df_processed[col])
    
    # Handle missing values in numeric columns
    for col in numeric_cols:
        df_processed[col].fillna(df_processed[col].median(), inplace=True)
    
    return df_processed, encoders if encode_categorical else None

def prepare_features_target(df, target_column):
    """Prepare features and target for modeling"""
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y

def split_and_scale(X, y, test_size=0.2, random_state=42, scale=True):
    """Split data and optionally scale features"""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    if scale:
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler
    
    return X_train, X_test, y_train, y_test, None
