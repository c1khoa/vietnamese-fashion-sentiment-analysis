import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2, mutual_info_classif
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from scipy.sparse import issparse, csr_matrix, hstack

from src.util import vietnamese_stopwords

class DummySelector:
    def fit(self, X, y=None): return self
    def transform(self, X): return X
    def fit_transform(self, X, y=None): return X

def build_text_vectorizer(
    vectorizer_type='tfidf',
    max_features=10000,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.85,
    norm='l2',
    sublinear_tf=True,
    stop_words=None,
    lowercase=False,
    token_pattern=r'(?u)\b\w+\b',
    binary=False
):
    if vectorizer_type == 'count':
        return CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            stop_words=stop_words or list(vietnamese_stopwords),
            token_pattern=token_pattern,
            binary=binary
        )
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        norm=norm,
        stop_words=stop_words or list(vietnamese_stopwords),
        token_pattern=token_pattern,
        lowercase=lowercase
    )

def select_features(X_train, y_train, X_test, k=5000):
    if X_train.shape[1] <= k:
        return X_train, X_test, None
    le = LabelEncoder()
    y_encoded = le.fit_transform(y_train)
    selector = SelectKBest(mutual_info_classif, k=k)
    X_train_selected = selector.fit_transform(X_train, y_encoded)
    X_test_selected = selector.transform(X_test)
    return X_train_selected, X_test_selected, selector

def feature_selection_kbest(X_train, y_train, X_test, k=5000, score_func=chi2, selector_name='feature_selector_chi2.joblib'):
    if X_train.shape[0] == 0 or X_train.shape[1] < k:
        selector = DummySelector()
        joblib.dump(selector, selector_name)
        return X_train, X_test, selector

    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train.astype(str) if isinstance(y_train, (pd.Series, np.ndarray)) else y_train)
    actual_k = min(k, X_train.shape[1])
    selector = SelectKBest(score_func, k=actual_k)

    try:
        X_train_selected = selector.fit_transform(X_train, y_train_encoded)
        X_test_selected = selector.transform(X_test)
    except:
        selector = DummySelector()
        X_train_selected = X_train
        X_test_selected = X_test

    joblib.dump(selector, selector_name)
    return X_train_selected, X_test_selected, selector

def simplified_feature_engineering(X_text_train, X_text_test, X_feat_train, X_feat_test):
    text_vectorizer = build_text_vectorizer()
    X_train_text_vec = text_vectorizer.fit_transform(X_text_train)
    X_test_text_vec = text_vectorizer.transform(X_text_test)

    scaler_numeric = MinMaxScaler()
    X_feat_train_scaled = scaler_numeric.fit_transform(X_feat_train)
    X_feat_test_scaled = scaler_numeric.transform(X_feat_test)

    if not issparse(X_feat_train_scaled):
        X_feat_train_scaled = csr_matrix(X_feat_train_scaled)
    if not issparse(X_feat_test_scaled):
        X_feat_test_scaled = csr_matrix(X_feat_test_scaled)

    X_train_combined = hstack([X_train_text_vec, X_feat_train_scaled])
    X_test_combined = hstack([X_test_text_vec, X_feat_test_scaled])

    return X_train_combined, X_test_combined, text_vectorizer, scaler_numeric

def select_features_for_xgboost(X_train, y_train_encoded, X_test, target_features=10000):
    n_features_original = X_train.shape[1]
    if n_features_original == 0:
        return X_train, X_test, None

    actual_target_features = min(target_features, n_features_original)
    if actual_target_features >= n_features_original or actual_target_features <= 0:
        return X_train, X_test, None

    k_for_selection = max(1, min(actual_target_features, n_features_original - 1 if n_features_original > 1 else 1))
    selector = SelectKBest(mutual_info_classif, k=k_for_selection)

    try:
        X_train_selected = selector.fit_transform(X_train, y_train_encoded)
        X_test_selected = selector.transform(X_test)
    except:
        return X_train, X_test, None

    return X_train_selected, X_test_selected, selector
