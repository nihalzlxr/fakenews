"use client";

import { useState } from "react";

interface Prediction {
  label: string;
  confidence: number;
  fake_prob: number;
  real_prob: number;
}

export default function Home() {
  const [text, setText] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");

  const handleAnalyze = async () => {
    if (!text.trim()) return;
    setIsLoading(true);
    setError("");
    setPrediction(null);

    try {
      const response = await fetch("http://localhost:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      if (!response.ok) throw new Error("Failed to analyze text");
      const data = await response.json();
      setPrediction(data);
    } catch (err) {
      setError("Server is not responding. Make sure the FastAPI backend is running.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <main className="min-h-screen bg-[#0f172a] text-slate-200 p-4 md:p-8 font-sans">
      <div className="max-w-4xl mx-auto space-y-8">
        {/* Header */}
        <header className="text-center space-y-4 py-8">
          <h1 className="text-4xl md:text-6xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-emerald-400">
            Fake News Detector
          </h1>
          <p className="text-slate-400 text-lg md:text-xl max-w-2xl mx-auto">
            Utilizing Gradient Boosting and NLP to identify misinformation with high precision.
          </p>
        </header>

        {/* Input Section */}
        <section className="bg-slate-800/50 backdrop-blur-xl border border-slate-700/50 rounded-3xl p-6 shadow-2xl">
          <textarea
            className="w-full h-64 bg-slate-900/50 border border-slate-700 rounded-2xl p-4 text-slate-200 placeholder-slate-500 focus:ring-2 focus:ring-blue-500 focus:border-transparent outline-none transition-all resize-none shadow-inner"
            placeholder="Paste the news article text here..."
            value={text}
            onChange={(e) => setText(e.target.value)}
          />
          <div className="mt-4 flex flex-col md:flex-row justify-between items-center gap-4">
            <span className="text-slate-500 text-sm">
              Characters: {text.length}
            </span>
            <button
              onClick={handleAnalyze}
              disabled={isLoading || !text.trim()}
              className={`px-10 py-4 rounded-xl font-bold text-lg transition-all transform active:scale-95 ${
                isLoading || !text.trim()
                  ? "bg-slate-700 text-slate-500 cursor-not-allowed"
                  : "bg-gradient-to-r from-blue-600 to-emerald-600 hover:from-blue-500 hover:to-emerald-500 text-white shadow-[0_0_20px_rgba(37,99,235,0.4)]"
              }`}
            >
              {isLoading ? (
                <div className="flex items-center gap-2">
                  <div className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Analyzing...
                </div>
              ) : (
                "Verify Content"
              )}
            </button>
          </div>
        </section>

        {/* Results Section */}
        {error && (
          <div className="bg-rose-500/10 border border-rose-500/50 text-rose-400 p-4 rounded-2xl text-center">
            {error}
          </div>
        )}

        {prediction && (
          <section className="animate-in fade-in slide-in-from-bottom-4 duration-700">
            <div className={`rounded-3xl p-8 border ${
              prediction.label === "REAL" 
                ? "bg-emerald-900/20 border-emerald-500/30" 
                : "bg-rose-900/20 border-rose-500/30"
            }`}>
              <div className="flex flex-col md:flex-row justify-between items-center gap-6">
                <div className="space-y-2 text-center md:text-left">
                  <p className="text-slate-400 uppercase tracking-widest text-sm font-semibold">Classification Result</p>
                  <h2 className={`text-5xl md:text-7xl font-black italic tracking-tighter ${
                    prediction.label === "REAL" ? "text-emerald-400" : "text-rose-400"
                  }`}>
                    {prediction.label}
                  </h2>
                </div>
                
                <div className="bg-slate-900/80 rounded-2xl p-6 min-w-[200px] text-center border border-white/5">
                  <p className="text-slate-500 text-sm mb-1">Confidence</p>
                  <span className="text-4xl font-mono font-bold text-white">
                    {prediction.confidence.toFixed(1)}%
                  </span>
                </div>
              </div>

              {/* Probability Bars */}
              <div className="mt-10 space-y-6">
                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <span className="text-emerald-400 font-medium">Authenticity Index</span>
                    <span className="text-slate-400">{prediction.real_prob.toFixed(1)}%</span>
                  </div>
                  <div className="h-4 bg-slate-900 rounded-full overflow-hidden border border-white/5">
                    <div 
                      className="h-full bg-gradient-to-r from-emerald-600 to-emerald-400 transition-all duration-1000 ease-out shadow-[0_0_10px_rgba(52,211,153,0.3)]"
                      style={{ width: `${prediction.real_prob}%` }}
                    />
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="flex justify-between text-sm">
                    <span className="text-rose-400 font-medium">Misinformation Risk</span>
                    <span className="text-slate-400">{prediction.fake_prob.toFixed(1)}%</span>
                  </div>
                  <div className="h-4 bg-slate-900 rounded-full overflow-hidden border border-white/5">
                    <div 
                      className="h-full bg-gradient-to-r from-rose-600 to-rose-400 transition-all duration-1000 ease-out shadow-[0_0_10px_rgba(244,63,94,0.3)]"
                      style={{ width: `${prediction.fake_prob}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>
          </section>
        )}
      </div>
    </main>
  );
}
