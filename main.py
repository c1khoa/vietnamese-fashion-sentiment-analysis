from src.pipeline import run_logistic_regression, run_naive_bayes, run_svm, prepare_data
from src.pipeline_xgb import main_xgboost_experiment as run_xgb

def main():
    result = prepare_data("svm")
    if result is None:
        return
    X_train, X_test, y_train, y_test, vectorizer, feature_selector = result
    run_naive_bayes(X_train, X_test, y_train, y_test, vectorizer, feature_selector)
    run_logistic_regression(X_train, X_test, y_train, y_test, vectorizer, feature_selector)
    run_svm(X_train, X_test, y_train, y_test, vectorizer, feature_selector)
    run_xgb()

    
if __name__ == "__main__":
    main()