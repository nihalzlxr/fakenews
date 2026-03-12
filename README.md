# Fake News Detection Project

This is a basic Fake News Detection system in Python, developed to identify whether a news article is real or fake using Natural Language Processing (NLP) and Machine Learning.

## Overview

This project implements the pipeline described for beginner-friendly Fake News Detection:

1. **Data Collection**: Supports a `news.csv` file with columns `text` and `label` (REAL/FAKE). If missing, it auto-generates a small dummy dataset.
2. **Text Preprocessing**: Cleans strings by removing non-alphabetic characters, converting to lowercase, and removing common English stopwords.
3. **Feature Extraction**: Converts text to numerical features using `TfidfVectorizer`.
4. **Machine Learning Classifier**: Trains a `PassiveAggressiveClassifier` via `scikit-learn` to classify text data.
5. **Evaluation**: Outputs current accuracy and a detailed confusion matrix.

## Setup Instructions

### Prerequisites

- Python 3.8+

### Installation

It's recommended to create a virtual environment first:

```bash
python3 -m venv venv
source venv/bin/activate
```

Next, install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Python Script

To run the detection script:

```bash
python fake_news_detector.py
```

The script will:

- Automatically download required NLTK stopwords.
- Check for `news.csv`. If not found, a sample dataset of 10 sentences will be created.
- Train the model and print the Evaluation metrics.

## Custom Dataset

To use a real dataset from Kaggle (for example: https://www.kaggle.com/code/therealsampat/fake-news-detection):

1. Download a dataset containing articles.
2. Extract and format it to have at least `text` and `label` columns where `label` dictates if it is 'REAL' or 'FAKE'.
3. Save it as `news.csv` in the same directory.
4. Run the script!
