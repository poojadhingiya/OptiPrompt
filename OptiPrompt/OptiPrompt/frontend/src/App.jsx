import React, { useState } from 'react';
import { Activity, ArrowRight, Search, Zap, Cpu } from 'lucide-react';
import './index.css';

function App() {
  const [prompt, setPrompt] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleOptimize = async (e) => {
    e.preventDefault();
    if (!prompt.trim()) return;

    setLoading(true);
    setResult(null);

    try {
      const response = await fetch('http://127.0.0.1:8000/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_prompt: prompt }),
      });
      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.error("Error optimizing prompt", error);
      alert("Error connecting to backend. Is it running?");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header>
        <div className="logo-container">
          <Zap className="text-primary" size={32} />
          <h1 className="logo-text">OptiPrompt</h1>
        </div>
        <p>Adaptive Prompt Optimization | Research & Comparison Demo</p>
      </header>

      <main>
        <div className="card">
          <h2>Input Raw Prompt</h2>
          <form onSubmit={handleOptimize}>
            <textarea
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="e.g., Explain machine learning to me."
              rows={3}
            />
            <button type="submit" disabled={loading} className="btn-primary">
              {loading ? (
                <>Comparing <Activity className="spin" size={18} /></>
              ) : (
                <>Run Comparison <ArrowRight size={18} /></>
              )}
            </button>
          </form>
        </div>

        {result && (
          <div className="results-container fade-in">
            <h2 className="section-title">Model Comparison</h2>
            <div className="comparison-grid">
              <div className="card comparison-box">
                <div className="badge gray">Baseline (Pre-trained)</div>
                <h3>Basic Enhancement</h3>
                <div className="scroll-content">
                  <p>{result.base}</p>
                </div>
              </div>

              <div className="card comparison-box border-primary">
                <div className="badge primary">OptiPrompt (Fine-tuned)</div>
                <h3>Optimized Prompt</h3>
                <div className="scroll-content">
                  <p className="text-highlight">{result.optimized}</p>
                </div>
              </div>
            </div>

            <div className="card">
              <h3><Activity size={20} /> Quantitative Performance (Requirement v)</h3>
              <div className="metrics-comparison">
                <table>
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>Baseline Model</th>
                      <th>OptiPrompt (Fine-tuned)</th>
                      <th>Gain (%)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {['bleu', 'rouge1', 'rougeL'].map(m => {
                      const base = result.base_metrics[m];
                      const opti = result.opti_metrics[m];
                      const gain = base > 0 ? ((opti - base) / base * 100).toFixed(1) : "N/A";
                      return (
                        <tr key={m}>
                          <td className="metric-name">{m.toUpperCase()}</td>
                          <td>{base.toFixed(3)}</td>
                          <td className="text-primary font-bold">{opti.toFixed(3)}</td>
                          <td className={opti > base ? "text-success" : ""}>
                            {opti > base ? `+${gain}%` : `${gain}%`}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}

export default App;
