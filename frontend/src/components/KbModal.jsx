import React from 'react';

export default function KbModal({ open, stats, onClose }) {
  if (!open) return null;

  return (
    <div className="modal-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Knowledge Base Details">
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h3>Indexed Knowledge Base</h3>
            <p className="modal-sub">Live telemetry from ChromaDB & preprocessing pipeline</p>
          </div>
          <button className="btn-icon" onClick={onClose} aria-label="Close modal">✕</button>
        </div>

        {!stats ? (
          <p className="modal-loading">Loading knowledge base stats…</p>
        ) : (
          <div className="modal-body">
            <div className="stat-grid">
              <div className="stat-box">
                <span className="stat-val">{stats.documents_indexed}</span>
                <span className="stat-lbl">PDF Documents</span>
              </div>
              <div className="stat-box">
                <span className="stat-val">{stats.total_chunks}</span>
                <span className="stat-lbl">Vector Chunks</span>
              </div>
              <div className="stat-box">
                <span className="stat-val">{stats.embedding?.dimensions || 384}d</span>
                <span className="stat-lbl">MiniLM Embeddings</span>
              </div>
              <div className="stat-box">
                <span className="stat-val">{stats.retrieval?.mode?.toUpperCase() || 'HYBRID'}</span>
                <span className="stat-lbl">Dense + BM25 RRF</span>
              </div>
            </div>

            <div className="kb-meta-row">
              <div><strong>Embedding model:</strong> {stats.embedding?.model_name} ({stats.embedding?.backend})</div>
              <div><strong>LLM engine:</strong> {stats.llm?.provider} ({stats.llm?.model})</div>
              <div><strong>Top-K / Abstain gate:</strong> K={stats.retrieval?.top_k}, min dense cos={stats.retrieval?.min_dense_similarity}</div>
            </div>

            <h4 className="kb-table-title">Preprocessing & Deduplication Summary</h4>
            <div className="kb-table-scroll">
              <table className="kb-table">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Sections (Kept/Raw)</th>
                    <th>FAQs (Kept/Raw)</th>
                    <th>₹ Restored</th>
                    <th>Tables</th>
                  </tr>
                </thead>
                <tbody>
                  {(stats.preprocessing_stats || []).map((row) => (
                    <tr key={row.source}>
                      <td className="mono">{row.source}</td>
                      <td>{row.kept_sections}/{row.raw_sections}</td>
                      <td>{row.kept_faqs}/{row.raw_faqs}</td>
                      <td>{row.rupee_symbols_preserved}</td>
                      <td>{row.tables_extracted}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
