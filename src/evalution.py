import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import matplotlib.pyplot as plt
import numpy as np
import contextlib
from pathlib import Path
from scipy.sparse import issparse, csr_matrix, hstack
from src.data_preprocessing import preprocess_vietnamese_text_xgboost, extract_text_features

from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import contextlib
from pathlib import Path

def evaluate_model(model, X_test, y_test, model_name="model", class_names=None):
    report_path = Path(__file__).resolve().parent.parent / 'reports' / f'evaluation_{model_name}.txt'
    with open(report_path, "a", encoding="utf-8") as f:
        with contextlib.redirect_stdout(f):
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

            print(f"Accuracy trên Test: {accuracy:.4f}")
            print(f"F1 Score (weighted): {f1:.4f}")
            print("\nBáo cáo phân loại:")
            print(classification_report(
                y_test,
                y_pred,
                zero_division=0,
                target_names=class_names.tolist() if class_names is not None else None
            ))

    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels = class_names.tolist() if class_names is not None else 'auto',
        yticklabels = class_names.tolist() if class_names is not None else 'auto'
    )
    plt.xlabel('Dự đoán', fontsize=12)
    plt.ylabel('Thực tế', fontsize=12)
    plt.tight_layout()
    plt.savefig(Path(__file__).resolve().parent.parent / 'reports' / f'confusion_matrix_{model_name}.png')
    plt.close()



def predict_new_text(text, model, vectorizer, feature_selector=None):
    processed_text = preprocess_vietnamese_text_xgboost(text)
    if not processed_text:
        return "UNKNOWN", 0.0

    text_vector = vectorizer.transform([processed_text])
    if feature_selector:
        text_vector = feature_selector.transform(text_vector)

    prediction = model.predict(text_vector)[0]
    probability = model.predict_proba(text_vector).max()

    return prediction, probability

def predict_with_xgboost_pipeline(text_input, model_pipeline, text_vectorizer_fitted,
                                  numeric_feature_scaler_fitted, label_encoder_instance,
                                  feature_selector_fitted=None):
    if not isinstance(text_input, str) or not text_input.strip():
        return "KHÔNG XÁC ĐỊNH", 0.0

    processed_text = preprocess_vietnamese_text_xgboost(text_input)
    if not processed_text:
        return "KHÔNG XÁC ĐỊNH (Rỗng sau tiền xử lý)", 0.0

    numeric_features_dict = extract_text_features(text_input)
    sorted_keys = sorted(numeric_features_dict.keys())
    numeric_features_array = np.array([[numeric_features_dict[key] for key in sorted_keys]])
    numeric_features_scaled = numeric_feature_scaler_fitted.transform(numeric_features_array)

    text_vector = text_vectorizer_fitted.transform([processed_text])

    if not issparse(numeric_features_scaled):
        numeric_features_scaled_sparse = csr_matrix(numeric_features_scaled)
    else:
        numeric_features_scaled_sparse = numeric_features_scaled

    combined_features = hstack([text_vector, numeric_features_scaled_sparse])

    if feature_selector_fitted:
        try:
            combined_features = feature_selector_fitted.transform(combined_features)
        except ValueError:
            return "LỖI FEATURE SELECTION", 0.0

    try:
        prediction_encoded = model_pipeline.predict(combined_features)[0]
        probabilities = model_pipeline.predict_proba(combined_features)[0]
        confidence = np.max(probabilities)
        prediction_original = label_encoder_instance.inverse_transform([prediction_encoded])[0]
    except Exception:
        return "LỖI DỰ ĐOÁN", 0.0

    return prediction_original, confidence
