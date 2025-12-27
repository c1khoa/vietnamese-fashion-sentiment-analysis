import numpy as np
import time
import contextlib
from pathlib import Path
from sklearn.model_selection import GridSearchCV, StratifiedKFold, RandomizedSearchCV
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from scipy.stats import loguniform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from src.util import vietnamese_stopwords
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.preprocessing import normalize
from src.util import vietnamese_stopwords


class CustomMultinomialNB(BaseEstimator, ClassifierMixin):
    def __init__(self, alpha=1.0, fit_prior=True):
        self.alpha = alpha
        self.fit_prior = fit_prior

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse='csr')
        self.classes_ = np.unique(y)
        class_count = np.array([np.sum(y == c) for c in self.classes_])
        smoothed_class_count = class_count + self.alpha
        self.class_log_prior_ = (
            np.log(smoothed_class_count / smoothed_class_count.sum()) if self.fit_prior
            else np.full_like(smoothed_class_count, fill_value=np.log(1.0 / len(self.classes_)))
        )

        self.feature_count_ = np.zeros((len(self.classes_), X.shape[1]))
        for idx, cls in enumerate(self.classes_):
            self.feature_count_[idx, :] = X[y == cls].sum(axis=0)

        smoothed_fc = self.feature_count_ + self.alpha
        smoothed_cc = smoothed_fc.sum(axis=1).reshape(-1, 1)
        self.feature_log_prob_ = np.log(smoothed_fc / smoothed_cc)
        return self

    def predict_log_proba(self, X):
        check_is_fitted(self, ['feature_log_prob_', 'class_log_prior_'])
        X = check_array(X, accept_sparse='csr')
        jll = X @ self.feature_log_prob_.T + self.class_log_prior_
        return jll

    def predict(self, X):
        log_probs = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_probs, axis=1)]


def train_naive_bayes(X_train, y_train):
    start_time = time.time()
    pipeline = ImbPipeline([
        ('vectorizer', TfidfVectorizer(stop_words=list(vietnamese_stopwords), token_pattern=r'\w{2,}')),
        ('smote', SMOTE(random_state=42)),
        ('nb', CustomMultinomialNB())
    ])
    param_grid = {
        'vectorizer__max_features': [5000, 8000, 10000],
        'vectorizer__ngram_range': [(1, 1), (1, 2)],
        'smote__k_neighbors': [3, 5, 7],
        'nb__alpha': np.logspace(-3, 1, 10),
        'nb__fit_prior': [True, False]
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    output_path = Path(__file__).resolve().parent.parent / 'reports' / 'evaluation_naive_bayes.txt'
    with open(output_path, "w", encoding="utf-8") as f:
        with contextlib.redirect_stdout(f):
            print(f"Thời gian huấn luyện: {time.time() - start_time:.2f}s")
            print(f"Tham số tốt nhất: {grid_search.best_params_}")
            print(f"Điểm F1 tốt nhất (CV): {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_


def train_logistic_regression(X_train, y_train):
    start_time = time.time()
    pipeline = ImbPipeline([
        ('smote', SMOTE(random_state=42)),
        ('lr', LogisticRegression(random_state=42, max_iter=1000))
    ])
    param_grid = {
        'smote__k_neighbors': [3, 5, 7],
        'lr__C': np.logspace(-3, 1, 7),
        'lr__solver': ['lbfgs'],
        'lr__penalty': ['l2']
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=cv, scoring='f1_weighted', n_jobs=-1, verbose=0
    )
    grid_search.fit(X_train, y_train)
    output_path = Path(__file__).resolve().parent.parent / 'reports' / 'evaluation_logistic_regression.txt'
    with open(output_path, "w", encoding="utf-8") as f:
        with contextlib.redirect_stdout(f):
            print(f"Thời gian huấn luyện: {time.time() - start_time:.2f}s")
            print(f"Tham số tốt nhất: {grid_search.best_params_}")
            print(f"Điểm F1 tốt nhất (CV): {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_

def train_svm(X_train, y_train):
    start_time = time.time()
    pipeline = ImbPipeline([
        ('vectorizer', TfidfVectorizer(stop_words=list(vietnamese_stopwords), token_pattern=r'\w{2,}')),
        ('selector', SelectKBest(mutual_info_classif)),
        ('smote', SMOTE(random_state=42)),
        ('classifier', SVC(random_state=42, probability=False))
    ])
    param_distributions = {
        'vectorizer__max_features': [5000, 8000, 10000],
        'vectorizer__ngram_range': [(1, 1), (1, 2), (1, 3)],
        'vectorizer__norm': ['l1', 'l2'],
        'selector__k': [5000, 7000, 10000],
        'smote__k_neighbors': [3, 5, 7],
        'classifier__C': loguniform(1, 100),
        'classifier__kernel': ['rbf', 'linear'],
        'classifier__gamma': loguniform(0.001, 10),
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    random_search = RandomizedSearchCV(
        pipeline, param_distributions, n_iter=50, cv=cv,
        scoring='f1_weighted', n_jobs=-1, verbose=1, random_state=42
    )
    random_search.fit(X_train, y_train)
    best_svm_pipeline = random_search.best_estimator_

    if isinstance(best_svm_pipeline.named_steps['classifier'], SVC) and not best_svm_pipeline.named_steps['classifier'].probability:
        retrain_pipeline_steps = [(name, estimator) for name, estimator in best_svm_pipeline.steps]
        for i, (name, estimator) in enumerate(retrain_pipeline_steps):
            if name == 'classifier' and isinstance(estimator, SVC):
                svm_params = estimator.get_params()
                svm_params['probability'] = True
                retrain_pipeline_steps[i] = ('classifier', SVC(**svm_params))
                break
        final_svm_pipeline = ImbPipeline(retrain_pipeline_steps)
        final_svm_pipeline.fit(X_train, y_train)
        best_svm_pipeline = final_svm_pipeline

    output_path = Path(__file__).resolve().parent.parent / 'reports' / 'evaluation_svm.txt'
    with open(output_path, "w", encoding="utf-8") as f:
        with contextlib.redirect_stdout(f):
            print(f"Thời gian huấn luyện: {time.time() - start_time:.2f}s")
            print(f"Tham số tốt nhất: {random_search.best_params_}")
            print(f"Điểm F1 tốt nhất (CV): {random_search.best_score_:.4f}")
    return best_svm_pipeline

def train_xgboost_model_optimized(X_train, y_train, n_classes):
    start_time = time.time()
    pipeline = ImbPipeline([
        ('smote', SMOTE(random_state=42, k_neighbors=3)),
        ('classifier', XGBClassifier(
            random_state=42,
            use_label_encoder=False,
            eval_metric='mlogloss' if n_classes > 2 else 'logloss',
            objective='multi:softprob' if n_classes > 2 else 'binary:logistic',
            tree_method='hist'
        ))
    ])
    param_dist = {
        'smote__k_neighbors': [3, 5],
        'classifier__n_estimators': [50, 100, 150],
        'classifier__max_depth': [3, 4, 5],
        'classifier__learning_rate': [0.05, 0.1, 0.2],
        'classifier__subsample': [0.7, 0.8],
        'classifier__colsample_bytree': [0.7, 0.8]
    }
    random_search = RandomizedSearchCV(
        pipeline, param_distributions=param_dist, n_iter=5,
        cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),
        scoring='f1_weighted', n_jobs=-1, verbose=1, random_state=42
    )
    random_search.fit(X_train, y_train)
    output_path = Path(__file__).resolve().parent.parent / 'reports' / 'evaluation_xgb.txt'
    with open(output_path, "w", encoding="utf-8") as f:
        with contextlib.redirect_stdout(f):
            print(f"Thời gian huấn luyện XGBoost (RandomizedSearch): {time.time() - start_time:.2f}s")
            print(f"Tham số XGBoost tốt nhất: {random_search.best_params_}")
            print(f"F1 score (CV) tốt nhất của XGBoost: {random_search.best_score_:.4f}")
    return random_search.best_estimator_