import joblib
from pathlib import Path
import warnings
import contextlib
import os
import time
warnings.filterwarnings("ignore")

from src.load_data import advanced_data_preparation
from src.feature_engineering import simplified_feature_engineering, select_features_for_xgboost
from src.train_model import train_xgboost_model_optimized
from src.evalution import evaluate_model, predict_with_xgboost_pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pandas as pd

def save_xgboost_assets(model_pipeline, text_vectorizer, numeric_scaler,
                        feature_selector, label_encoder, model_info):
    save_dir = f'{Path(__file__).resolve().parent.parent}/models'
    os.makedirs(save_dir, exist_ok=True)
    joblib.dump(model_pipeline, os.path.join(save_dir, 'xgboost_pipeline.joblib'))
    joblib.dump(text_vectorizer, os.path.join(save_dir, 'text_vectorizer.joblib'))
    joblib.dump(numeric_scaler, os.path.join(save_dir, 'numeric_scaler.joblib'))
    joblib.dump(label_encoder, os.path.join(save_dir, 'label_encoder.joblib'))
    if feature_selector:
        joblib.dump(feature_selector, os.path.join(save_dir, 'feature_selector.joblib'))
    joblib.dump(model_info, os.path.join(save_dir, 'model_info.joblib'))

def load_xgboost_assets():
    save_dir = f'{Path(__file__).resolve().parent.parent}/models'
    try:
        model_pipeline = joblib.load(os.path.join(save_dir, 'xgboost_pipeline.joblib'))
        text_vectorizer = joblib.load(os.path.join(save_dir, 'text_vectorizer.joblib'))
        numeric_scaler = joblib.load(os.path.join(save_dir, 'numeric_scaler.joblib'))
        label_encoder = joblib.load(os.path.join(save_dir, 'label_encoder.joblib'))
        feature_selector = None
        if os.path.exists(os.path.join(save_dir, 'feature_selector.joblib')):
            feature_selector = joblib.load(os.path.join(save_dir, 'feature_selector.joblib'))
        model_info = {}
        if os.path.exists(os.path.join(save_dir, 'model_info.joblib')):
            model_info = joblib.load(os.path.join(save_dir, 'model_info.joblib'))
        return model_pipeline, text_vectorizer, numeric_scaler, feature_selector, label_encoder, model_info
    except Exception:
        return None, None, None, None, None, None

def main_xgboost_experiment():
    total_start_time = time.time()
    data_load_result = advanced_data_preparation(filepath = f'{Path(__file__).resolve().parent.parent}/data/train.csv')
    if data_load_result[0] is None:
        return

    X_text_train, X_text_test, X_feat_train, X_feat_test, y_train_encoded, y_test_encoded, main_label_encoder = data_load_result

    X_train_combined, X_test_combined, fitted_text_vectorizer, num_scaler = simplified_feature_engineering(
        X_text_train, X_text_test,
        X_feat_train.values if isinstance(X_feat_train, pd.DataFrame) else X_feat_train,
        X_feat_test.values if isinstance(X_feat_test, pd.DataFrame) else X_feat_test
    )

    use_feature_selection = True
    target_num_features = 8000

    if use_feature_selection:
        X_train_selected, X_test_selected, feat_selector = select_features_for_xgboost(
            X_train_combined, y_train_encoded, X_test_combined, target_features=target_num_features
        )
    else:
        X_train_selected, X_test_selected, feat_selector = X_train_combined, X_test_combined, None

    if X_train_selected is None or X_train_selected.shape[0] == 0:
        return

    n_classes = len(main_label_encoder.classes_)
    final_xgboost_pipeline = train_xgboost_model_optimized(X_train_selected, y_train_encoded, n_classes)

    f1_on_test = evaluate_model(final_xgboost_pipeline, X_test_selected, y_test_encoded, model_name="xgb", class_names=main_label_encoder.classes_)

    run_info = {
        'best_hyperparameters': final_xgboost_pipeline.get_params(),
        'f1_test': f1_on_test,
        'total_duration_seconds': time.time() - total_start_time,
        'n_training_samples': X_train_selected.shape[0],
        'n_features_final': X_train_selected.shape[1],
        'label_classes': main_label_encoder.classes_.tolist()
    }
    save_xgboost_assets(final_xgboost_pipeline, fitted_text_vectorizer, num_scaler,
                        feat_selector, main_label_encoder, run_info)

    loaded_assets = load_xgboost_assets()
    if loaded_assets[0] is not None:
        l_model, l_txt_vec, l_num_scaler, l_selector, l_encoder, _ = loaded_assets
        sample_texts = [
            "shop giao hàng nhanh, sản phẩm chất lượng tốt, mình rất thích",
            "quá tệ, không bao giờ mua lại",
            "áo đẹp nhưng hơi rộng so với mình",
            "excellent, good job shop!"
        ]
        output_path = Path(__file__).resolve().parent.parent / 'reports' / 'evaluation_xgb.txt'
        with open(output_path, "w", encoding="utf-8") as f:
            with contextlib.redirect_stdout(f):
                for text in sample_texts:
                    pred, conf = predict_with_xgboost_pipeline(
                        text, l_model, l_txt_vec, l_num_scaler, l_encoder, l_selector
                    )
                    print(f"\nVăn bản: '{text}'\n-> Dự đoán: {pred} (Confidence: {conf:.2%})")

main_xgboost_experiment()