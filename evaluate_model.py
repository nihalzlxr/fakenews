import pickle
import pandas as pd
import re, string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

print("Loading data to analyze true word distributions...")
fake_df = pd.read_csv('Fake.csv')
true_df = pd.read_csv('True.csv')

with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

feature_names = tfidf.get_feature_names_out()

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

text_to_test = "Alabama Secretary of State John Merrill said he will certify Democratic Senator-elect Doug Jones as winner on Thursday despite opponent Roy Moore's challenge, in a phone call on CNN."
cleaned = "alabama secretari state john merril said certifi democrat senatorelect doug jone winner thursday despit oppon roy moor challeng phone call cnn"
vectorized = tfidf.transform([cleaned])

print("\n--- Examining text against dataset patterns ---")
from scipy.sparse import find
row, col, val = find(vectorized)
for c, v in zip(col, val):
    word = feature_names[c]
    
    # Check frequencies of original stemmed words appearing
    try:
        fake_contains = fake_df['text'].str.contains(word, case=False, na=False).sum()
        true_contains = true_df['text'].str.contains(word, case=False, na=False).sum()
        
        total = fake_contains + true_contains
        if total > 0:
            fake_pct = (fake_contains / total) * 100
            true_pct = (true_contains / total) * 100
            print(f"Word: '{word:<15}' | Total Occs: {total:<5} | Fake: {fake_pct:4.1f}% | Real: {true_pct:4.1f}%")
        else:
             print(f"Word: '{word:<15}' | Never appears in dataset")
    except Exception as e:
        print(f"Failed regex for: {word}")

