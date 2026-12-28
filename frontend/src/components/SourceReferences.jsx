import React, { useState } from 'react';

export default function SourceReferences({ sources }) {
  const [expandedIdx, setExpandedIdx] = useState(null);
  if (!sources || sources.length === 0) return null;

  return (
    <div className="sources-wrap">
      <div className="sources-title">
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
          <polyline points="14 2 14 8 20 8" />
        </svg>
        <span>Verified Sources ({sources.length})</span>
      </div>

      <div className="sources-list">
        {sources.map((src, idx) => {
          const isOpen = expandedIdx === idx;
          const pct = Math.round((src.relevance_score || 0) * 100);
          return (
            <div key={idx} className={`source-card ${isOpen ? 'open' : ''}`}>
              <button
                type="button"
                className="source-summary"
                onClick={() => setExpandedIdx(isOpen ? null : idx)}
              >
                <div className="source-main">
                  <span className="source-doc">{src.document}</span>
                  <span className="source-meta-sep">·</span>
                  <span className="source-page">p.{src.page}</span>
                  {src.policy_ref && <span className="source-ref-tag">{src.policy_ref}</span>}
                </div>
                <div className="source-score-wrap">
                  <span className="score-bar" title={`Relevance score: ${pct}%`}>
                    <span className="score-fill" style={{ width: `${Math.min(100, pct)}%` }} />
                  </span>
                  <span className="score-num">{pct}%</span>
                  <span className="chevron">{isOpen ? '▲' : '▼'}</span>
                </div>
              </button>

              <div className="source-section-line">{src.section}</div>

              {isOpen && (
                <div className="source-details">
                  <p className="source-snippet">{src.snippet}</p>
                  <div className="source-detail-meta">
                    {src.document_code && <span>Code: {src.document_code}</span>}
                    {src.effective_date && <span>Effective: {src.effective_date}</span>}
                    <span>Dense cos: {Number(src.dense_similarity || 0).toFixed(3)}</span>
                  </div>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
