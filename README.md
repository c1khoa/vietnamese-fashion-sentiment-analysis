# Sentiment Analysis of Online Reviews for Fashion Retail Products and Services

## Project Overview
This project focuses on sentiment analysis of online customer reviews related to product quality and service experience in the fashion retail domain. The objective is to apply machine learning models to classify Vietnamese text into three sentiment categories:
- Positive (POS)
- Negative (NEG)
- Neutral (NEU)

## Dataset
- **Source:** Kaggle – Vietnamese Sentiment Analysis Dataset  
- **Size:** 31,461 customer reviews  
- **Label Distribution:**
  - POS: 20,000
  - NEG: 7,500
  - NEU: 5,000
- **Data Characteristics:**
  - Average length: 9 words per sentence
  - Unique vocabulary size: 13,899

## Preprocessing Pipeline
- **Basic Cleaning:** Lowercasing, removal of emojis, URLs, numbers, and punctuation  
- **Text Normalization:** Handling teencode, abbreviations, and repeated characters  
- **Tokenization:** Vietnamese word segmentation using PyVi (VnCoreNLP)  
- **Noise Filtering:** Removal of stopwords and short tokens  
- **Vectorization:** TF-IDF  
- **Data Balancing:** Random Oversampling  

## Implemented Models

| Model                | Accuracy | F1-Score (Weighted) | Training Time |
|----------------------|----------|----------------------|---------------|
| Logistic Regression  | 0.74     | 0.75                 | 173s          |
| XGBoost              | 0.73     | 0.72                 | 280s          |
| Naive Bayes          | 0.72     | 0.73                 | 251s          |
| SVM                  | 0.72     | 0.73                 | 6,913s        |

## Optimization Techniques
- **GridSearchCV:** Naive Bayes, Logistic Regression  
- **RandomizedSearchCV:** SVM, XGBoost  
- **Cross Validation:** 5-fold cross-validation for all models  

## Key Results
- **Best-performing model:** Logistic Regression  
  - F1-score: 0.75  
  - Accuracy: 0.74  
- **Challenges:** Confusion between NEU and NEG labels due to overlapping feature representations  
- **Strengths:** Strong performance in predicting POS and NEG sentiments  

## Limitations
- Class imbalance negatively affects minority class performance  
- Traditional machine learning models fail to capture deep contextual semantics  
- Preprocessing steps may remove important information (e.g., negation cues)  

## Technologies
- **Programming Language:** Python  
- **NLP Libraries:** PyVi, VnCoreNLP  
- **Machine Learning Libraries:** Scikit-learn, XGBoost  
- **Vectorization:** TF-IDF  
- **Evaluation Metrics:** Accuracy, F1-Score, Confusion Matrix  
