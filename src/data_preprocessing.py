import pandas as pd
import numpy as np
import re
import emoji
import string
from pyvi import ViTokenizer
from sklearn.ensemble import IsolationForest
from scipy.sparse import issparse
from src.util import (teencode_map, 
                  vietnamese_stopwords, 
                  emotion_words)

def remove_emoji(text):
    return emoji.replace_emoji(text, replace='')

def normalize_repeated_chars(text):
    return re.sub(r'(.)\1+', r'\1', text)

def preprocess_vietnamese_text(text):
    if not isinstance(text, str) or pd.isna(text):
        return ''
    text = text.lower()
    text = remove_emoji(text)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', ' ', text)
    words = text.split()
    normalized_words = [teencode_map.get(word, word) for word in words]
    text = ' '.join(normalized_words)
    text = normalize_repeated_chars(text)
    try:
        text = ViTokenizer.tokenize(text)
    except:
        text = ' '.join(text.split())
    tokens = [word for word in text.replace("_", " ").split()
              if word not in vietnamese_stopwords and len(word) > 1]
    return ' '.join(tokens)

def preprocess_vietnamese_text_xgboost(text_input):
    if not isinstance(text_input, str) or pd.isna(text_input):
        return ''
    text = text_input.lower().strip()
    text = remove_emoji_xgboost(text)
    text = re.sub(r'http\S+|www\S+|https\S+', ' url ', text)
    text = re.sub(r'\S+@\S+', ' email ', text)
    words = text.split()
    normalized_words = [teencode_map.get(re.sub(r'(.)\1{2,}', r'\1\1', word), re.sub(r'(.)\1{2,}', r'\1\1', word)) for word in words]
    text = ' '.join(normalized_words)
    text = re.sub(r'\b\d+[kK]\b', ' giá_tiền_k ', text)
    text = re.sub(r'\b\d+\b', ' số_đơn_lẻ ', text)
    text = re.sub(r'[!]{2,}', ' cảm_xúc_mạnh_dương ', text)
    text = re.sub(r'[?]{2,}', ' rất_thắc_mắc ', text)
    text = re.sub(r'[.]{3,}', ' dấu_ba_chấm ', text)
    text = re.sub(r'[^\w\s\dđĐáàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ_]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    try:
        text_tokenized = ViTokenizer.tokenize(text)
    except:
        text_tokenized = ' '.join(text.split())
    tokens = [
        word_token for word_token in text_tokenized.split()
        if word_token not in vietnamese_stopwords and
           len(word_token) > 1 and
           word_token not in [
               'url', 'email', 'số_đơn_lẻ', 'giá_tiền_k',
               'dấu_ba_chấm', 'cảm_xúc_mạnh_dương', 'rất_thắc_mắc'
           ]
    ]
    return ' '.join(tokens)

def remove_emoji_xgboost(text):
    positive_emojis = ['😊', '😍', '🥰', '😘', '👍', '❤️', '💕', '😁', '😄', '🤗', '👌', '✨', '⭐', '💖', '💯', '🎉', '🎈']
    negative_emojis = ['😞', '😢', '😭', '😡', '👎', '💔', '😤', '😠', '🙄', '😒', '😔', '😩', '😫', '😨', '😥']
    emoji_sentiment_tokens = []
    if any(e in text for e in positive_emojis):
        emoji_sentiment_tokens.append('cảm_xúc_tích_cực')
    if any(e in text for e in negative_emojis):
        emoji_sentiment_tokens.append('cảm_xúc_tiêu_cực')
    text_no_emoji = emoji.replace_emoji(text, replace='')
    return text_no_emoji + ' ' + ' '.join(emoji_sentiment_tokens) if emoji_sentiment_tokens else text_no_emoji

def extract_text_features(text_input):
    features = {
        'text_length': 0,
        'word_count': 0,
        'upper_ratio': 0.0,
        'punct_count': 0,
        'digit_count': 0,
        'emotion_score': 0
    }
    if not isinstance(text_input, str) or pd.isna(text_input):
        return features
    text = text_input
    features['text_length'] = len(text)
    words_for_count = text.split()
    features['word_count'] = len(words_for_count)
    features['upper_ratio'] = sum(1 for c in text if c.isupper()) / max(len(text), 1)
    features['punct_count'] = sum(1 for c in text if c in string.punctuation)
    features['digit_count'] = sum(1 for c in text if c.isdigit())
    normalized_temp_words = [teencode_map.get(word, word) for word in text.lower().split()]
    emotion_score = sum(emotion_words.get(word, 0) for word in normalized_temp_words)
    features['emotion_score'] = emotion_score
    return features

def detect_and_remove_outliers(X, y, contamination=0.05):
    if X.shape[0] == 0:
        return X, y
    X_dense = X.toarray() if issparse(X) else X
    if X_dense.shape[0] == 0:
        return X, y
    iso_forest = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    try:
        outliers = iso_forest.fit_predict(X_dense)
    except:
        return X, y
    mask = outliers != -1
    X_filtered = X[mask, :] if issparse(X) else X_dense[mask]
    y_filtered = y[mask] if isinstance(y, np.ndarray) else y.iloc[mask] if isinstance(y, pd.Series) else y
    return X_filtered, y_filtered
