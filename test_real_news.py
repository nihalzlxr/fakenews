import pickle
import pandas as pd

with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

# The preprocessing logic
import re, string
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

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

def predict_news(text, label):
    cleaned = preprocess_text(text)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)[0]
    proba = model.predict_proba(vectorized)[0]
    result = 'REAL ✅' if prediction == 1 else 'FAKE ❌'
    print(f"\n--- Testing {label} ---")
    print(f"Prediction: {result} (Real: {proba[1]:.2f}, Fake: {proba[0]:.2f})")

# Let's test if we add "WASHINGTON (Reuters)" to the front of generic news
predict_news(
    "WASHINGTON (Reuters) - Apple Inc. reported its third-quarter earnings on Tuesday, beating Wall Street expectations with strong iPhone sales and growth in its services division. The tech giant's revenue reached $81.4 billion, up 36% from the previous year.",
    "Generic Tech News + 'WASHINGTON (Reuters)'"
)

predict_news(
    "WASHINGTON (Reuters) - Researchers at MIT have developed a new solar cell material that could double the efficiency of current panels. The breakthrough, published in the journal Nature, uses a novel perovskite structure.",
    "Generic Science News + 'WASHINGTON (Reuters)'"
)

# And what if we remove "Reuters" from an actual true dataset row?
true_df = pd.read_csv('True.csv')
true_text = true_df['text'].iloc[0]
true_text_no_reuters = true_text.replace("WASHINGTON (Reuters) - ", "")

predict_news(
    true_text_no_reuters,
    "Exact copy-paste from True.csv BUT removed 'WASHINGTON (Reuters)'"
)

