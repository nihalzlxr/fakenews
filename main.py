from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import numpy as np
import pickle
import os
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from fastapi.middleware.cors import CORSMiddleware

# Initialize FastAPI
app = FastAPI(title="Fake News Detector API")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load NLTK resources
nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()

def preprocess_text(text):
    text = str(text)
    # Remove publisher leaks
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

# Models files
MODEL_FILE = "gb_model_fixed.pkl"
VECTORIZER_FILE = "gb_vectorizer_fixed.pkl"

if not os.path.exists(MODEL_FILE) or not os.path.exists(VECTORIZER_FILE):
    raise RuntimeError("Model files not found. Please run training first.")

# Load models
with open(MODEL_FILE, 'rb') as f:
    model = pickle.load(f)
with open(VECTORIZER_FILE, 'rb') as f:
    tfidf = pickle.load(f)

class NewsInput(BaseModel):
    text: str

class PredictionOutput(BaseModel):
    label: str
    confidence: float
    fake_prob: float
    real_prob: float

@app.post("/predict", response_model=PredictionOutput)
async def predict(news: NewsInput):
    if not news.text.strip():
        raise HTTPException(status_code=400, detail="Empty text provided")
    
    cleaned = preprocess_text(news.text)
    vectorized = tfidf.transform([cleaned])
    
    prediction = model.predict(vectorized)[0]
    proba = model.predict_proba(vectorized)[0]
    
    return {
        "label": "REAL" if prediction == 1 else "FAKE",
        "confidence": float(proba[prediction]) * 100,
        "fake_prob": float(proba[0]) * 100,
        "real_prob": float(proba[1]) * 100
    }

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
