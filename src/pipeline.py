import joblib
from pathlib import Path
import warnings
import contextlib
warnings.filterwarnings("ignore")

from src.load_data import load_and_prepare_data
from src.feature_engineering import build_text_vectorizer, select_features
from src.train_model import train_naive_bayes, train_logistic_regression, train_svm
from src.evalution import evaluate_model, predict_new_text

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def prepare_data(model_name):
    data_path = f'{Path(__file__).resolve().parent.parent}/data/train.csv'
    if model_name == "svm":
        X_original, y_original = load_and_prepare_data(data_path, model_name="svm")
        if X_original is None or y_original is None or X_original.empty:
            return

        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_original)

        if len(label_encoder.classes_) < 2:
            return

        try:
            X_train, X_test, y_train_encoded, y_test_encoded = train_test_split(
                X_original, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
            )
        except ValueError:
            X_train, X_test, y_train_encoded, y_test_encoded = train_test_split(
                X_original, y_encoded, test_size=0.2, random_state=42
            )
        return X_train, X_test, y_train_encoded, y_test_encoded, None, None
    else:
        X_train, X_test, y_train, y_test = load_and_prepare_data(data_path)
        if X_train is None:
            return None

        vectorizer = build_text_vectorizer(vectorizer_type='tfidf')
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        X_train_selected, X_test_selected, feature_selector = select_features(
            X_train_vec, y_train, X_test_vec, k=5000
        )

        return X_train_selected, X_test_selected, y_train, y_test, vectorizer, feature_selector

def evaluate_and_save(model, X_test, y_test, vectorizer, feature_selector, model_name="model"):
    evaluate_model(model, X_test, y_test, model_name)
    base_path = Path(__file__).resolve().parent.parent
    joblib.dump(model, base_path / f"models/{model_name}.joblib")
    if vectorizer:
        joblib.dump(vectorizer, base_path / "models/vectorizer.joblib")
    if feature_selector:
        joblib.dump(feature_selector, base_path / "models/feature_selector.joblib")

    if model_name in ["naive_bayes", "svm"]:
        sample_texts = [
            "Sản phẩm tốt, giao hàng nhanh",
            "Dịch vụ tệ, nhân viên không nhiệt tình",
            "Chất lượng bình thường, không có gì đặc biệt"
        ]
    elif model_name == "logistic_regression":
        sample_texts = [
        "Sản phẩm tốt, giao hàng nhanh",
        "Dịch vụ tệ, nhân viên không nhiệt tình",
        "Chất lượng bình thường, không có gì đặc biệt",
        "quá tệ, không bao giờ quay lại",
        "rất hài lòng với chất lượng sản phẩm"
        ]

    with open(base_path / f"reports/evaluation_{model_name}.txt", "a", encoding="utf-8") as f:
        with contextlib.redirect_stdout(f):
            print("\nVí dụ dự đoán:")
            for text in sample_texts:
                pred, prob = predict_new_text(text, model, vectorizer, feature_selector)
                print(f"Văn bản: '{text}'\n-> Dự đoán: {pred} (Độ tin cậy: {prob:.2%})\n")

def run_naive_bayes(X_train, X_test, y_train, y_test, vectorizer, feature_selector):
    model = train_naive_bayes(X_train, y_train)
    evaluate_and_save(model, X_test, y_test, vectorizer, feature_selector, model_name="naive_bayes")

def run_logistic_regression(X_train, X_test, y_train, y_test, vectorizer, feature_selector):
    model = train_logistic_regression(X_train, y_train)
    evaluate_and_save(model, X_test, y_test, vectorizer, feature_selector, model_name="logistic_regression")

def run_svm(X_train, X_test, y_train, y_test, vectorizer, feature_selector):
    model = train_svm(X_train, y_train)
    evaluate_and_save(model, X_test, y_test, vectorizer, feature_selector, model_name="svm")