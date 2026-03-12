# Fake News Detection Project Reference

This document provides a technical overview of the Fake News Detection system, outlining the architecture, algorithms, and tools used for implementation.

## 🚀 Project Overview
The goal of this project is to build a machine learning pipeline that classifies news articles as either **REAL** or **FAKE** based on their textual content.

---

## 🛠️ Technology Stack
- **Language**: Python 3.x
- **Data Manipulation**: `pandas`, `numpy`
- **Natural Language Processing (NLP)**: `nltk`, `re` (Regular Expressions)
- **Machine Learning**: `scikit-learn`
- **Visualization**: `matplotlib`, `seaborn`

---

## 🧠 Core NLP Techniques & Concepts

### 1. Text Preprocessing
Raw news text is cleaned through a multi-step pipeline to reduce noise and standardize input:
- **Lowercasing**: Converting all text to lowercase for uniformity.
- **Regex Cleaning**: Removing URLs, HTML tags, punctuation, and numbers.
- **Stopword Removal**: Filtering out common filler words (e.g., "the", "is", "at") using the NLTK corpus.
- **Stemming**: Using the **PorterStemmer** to reduce words to their root form (e.g., "running" → "run").

### 2. Feature Extraction (TF-IDF)
Since models cannot "read" text, we convert it into numerical vectors using **TF-IDF Vectorization** (*Term Frequency-Inverse Document Frequency*).
- **N-grams (1, 2)**: The model considers both single words and two-word phrases (e.g., "White House") to capture more context.
- **Max Features (5000)**: Limits the vocabulary to the 5000 most significant words to ensure computational efficiency.

---

## 📉 Machine Learning Algorithms
The project implements and compares four distinct classification algorithms:

1. **Logistic Regression**: A linear model used as a baseline, excellent for high-dimensional text data.
2. **Decision Tree**: A non-linear model that splits data based on feature importance.
3. **Random Forest**: An ensemble of many Decision Trees that improves accuracy and prevents overfitting.
4. **Gradient Boosting**: A powerful boosting technique that builds trees sequentially to minimize errors from previous ones.

---

## 📊 Evaluation Metrics
Performance is measured using:
- **Accuracy**: The percentage of correct predictions.
- **Precision & Recall**: Measuring the quality of "Real" vs "Fake" detection for balanced results.
- **F1-Score**: The harmonic mean of precision and recall.
- **Confusion Matrix**: A visual breakdown of True Positives, True Negatives, False Positives (Type I error), and False Negatives (Type II error).

---

## 📂 Project Structure
- `Fake.csv` / `True.csv`: Raw datasets.
- `fake_news_detector.py`: Main processing and training script.
- `requirements.txt`: Project dependencies.
- `*.png`: Generated performance visualizations.

---
*Created for future reference on 2026-03-12.*
