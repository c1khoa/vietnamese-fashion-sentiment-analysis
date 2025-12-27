import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from src.data_preprocessing import (
    preprocess_vietnamese_text,
    preprocess_vietnamese_text_xgboost,
    extract_text_features
)

def load_and_prepare_data(filepath, model_name=None):
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        return None, None, None, None

    if 'start' in df.columns:
        df = df.drop(columns=['start'])

    df = df.dropna(subset=['content', 'label'])
    df['processed_text'] = df['content'].apply(preprocess_vietnamese_text)
    df = df[df['processed_text'].str.len() > 0]

    X = df['processed_text']
    y = df['label']

    if model_name == "svm":
        return X, y

    try:
        return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    except ValueError:
        return train_test_split(X, y, test_size=0.2, random_state=42)

def advanced_data_preparation(filepath):
    try:
        df = pd.read_csv(filepath, encoding='utf-8')
    except Exception:
        try:
            df = pd.read_csv(filepath, encoding='cp1252')
        except:
            df = pd.read_csv(filepath, encoding='latin1')

    if 'start' in df.columns:
        df = df.drop(columns=['start'])

    df = df.dropna(subset=['content', 'label'])
    df = df.drop_duplicates(subset=['content'], keep='first')

    df['processed_text'] = df['content'].apply(preprocess_vietnamese_text_xgboost)
    text_features_list = df['content'].apply(extract_text_features)
    feature_df = pd.DataFrame(text_features_list.tolist(), index=df.index)

    valid_text_mask = df['processed_text'].str.len() > 5
    df_final = df[valid_text_mask].copy()
    feature_df_final = feature_df[valid_text_mask].copy()

    if df_final.empty:
        return None, None, None, None, None, None

    X_text = df_final['processed_text']
    X_features = feature_df_final
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(df_final['label'])

    X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test = train_test_split(
        X_text, X_features, y_encoded, test_size=0.1, stratify=y_encoded, random_state=42
    )

    return X_text_train, X_text_test, X_feat_train, X_feat_test, y_train, y_test, label_encoder
