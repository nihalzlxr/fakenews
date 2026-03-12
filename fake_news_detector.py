import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = str(text)
    
    # NEW: Remove the data leak! 
    # Real news articles often start with "City (Publisher) -" e.g. "WASHINGTON (Reuters) -"
    # If we don't remove this, the model just learns "Reuters = Real", breaking real-world predictions.
    # This regex looks for up to 5 words, optionally in parentheses, followed by a dash at the start of the string.
    text = re.sub(r'^.*?(?:Reuters|The New York Times|CNN|Fox News|BBC|NPR|The Guardian|Washington Post).*?- ', '', text, flags=re.IGNORECASE)
    # Also catch generic "CITY (Publisher) -" patterns like "WASHINGTON (Reuters) -"
    text = re.sub(r'^[A-Z\s]+ \([a-zA-Z\s]+\) - ', '', text)
    
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

MODEL_FILE = "gb_model_fixed.pkl"
VECTORIZER_FILE = "gb_vectorizer_fixed.pkl"

if not os.path.exists(MODEL_FILE) or not os.path.exists(VECTORIZER_FILE):
    print("Training model (this will only happen once)...")
    fake_df = pd.read_csv('Fake.csv')
    true_df = pd.read_csv('True.csv')
    fake_df['label'] = 0
    true_df['label'] = 1
    df = pd.concat([fake_df, true_df], ignore_index=True)
    
    df['content'] = df['title'] + ' ' + df['text']
    print("Preprocessing training data...")
    df['content'] = df['content'].apply(preprocess_text)
    
    X = df['content']
    y = df['label']
    
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_tfidf = tfidf.fit_transform(X)
    
    from sklearn.ensemble import GradientBoostingClassifier
    model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    model.fit(X_tfidf, y)
    
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_FILE, 'wb') as f:
        pickle.dump(tfidf, f)
    print("Model trained and saved!")
else:
    print("Loading pre-trained model...")
    with open(MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_FILE, 'rb') as f:
        tfidf = pickle.load(f)

def predict_news(text):
    cleaned = preprocess_text(text)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    proba = model.predict_proba(vectorized)[0]

    label = 'REAL ✅' if prediction == 1 else 'FAKE ❌'
    confidence = proba[prediction] * 100

    print(f'Prediction  : {label}')
    print(f'Confidence  : {confidence:.2f}%')
    print(f'Fake prob   : {proba[0]*100:.2f}%')
    print(f'Real prob   : {proba[1]*100:.2f}%')

print('\n=======================================================')
print('  Fake News Detector - Interactive Mode')
print('=======================================================')
print('Enter any news text to check if it is fake or real.')
print("Type 'exit' or 'quit' to stop.\n")

while True:
    try:
        user_input = input('Enter news text (type exit to quit): ')
        if user_input.lower() in ['exit', 'quit']:
            break
        if not user_input.strip():
            continue
            
        print('\n── Analyzing ──')
        predict_news(user_input)
        print('-'*55 + '\n')
    except (KeyboardInterrupt, EOFError):
        print('\nExiting...')
        break

print('Thanks for using the Fake News Detector!')
