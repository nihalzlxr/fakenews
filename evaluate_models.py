import pandas as pd
import numpy as np
import os
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

nltk.download('stopwords', quiet=True)

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = str(text)
    text = re.sub(r'^.*?(?:Reuters|The New York Times|CNN|Fox News|BBC|NPR|The Guardian|Washington Post).*?- ', '', text, flags=re.IGNORECASE)
    text = re.sub(r'^[A-Z\s]+ \([a-zA-Z\s]+\) - ', '', text)
    text = text.lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

print("Loading data...")
fake_df = pd.read_csv('Fake.csv')
true_df = pd.read_csv('True.csv')
# Sample data for faster evaluation
fake_df = fake_df.sample(n=5000, random_state=42)
true_df = true_df.sample(n=5000, random_state=42)

fake_df['label'] = 0
true_df['label'] = 1
df = pd.concat([fake_df, true_df], ignore_index=True)

df['content'] = df['title'] + ' ' + df['text']
print("Preprocessing data...")
df['content'] = df['content'].apply(preprocess_text)

X = df['content']
y = df['label']

print("Vectorizing...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X_tfidf = tfidf.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_tfidf, y, test_size=0.2, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

print("\nModel Accuracies (on testing set):")
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"{name:20} : {acc*100:.1f}%")

