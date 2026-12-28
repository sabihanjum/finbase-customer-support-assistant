import React from 'react';

export default function Header({ health, onNewChat, onOpenKb, hasMessages }) {
  const isOnline = health?.ready;
  const providerLabel =
    health?.llm_provider === 'gemini'
      ? 'Gemini Grounded'
      : health?.llm_provider === 'openai'
      ? 'OpenAI Grounded'
      : health?.llm_provider === 'extractive_fallback'
      ? 'Extractive Mode'
      : 'Connecting…';

  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand-mark" aria-hidden="true">
          <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 2L4 5v6c0 5.5 3.4 10.6 8 12 4.6-1.4 8-6.5 8-12V5l-8-3z" />
            <path d="M9 12l2 2 4-4" />
          </svg>
        </div>
        <div>
          <h1 className="brand-title">FinBase Support</h1>
          <div className="brand-sub">
            <span className={`status-dot ${isOnline ? 'online' : 'offline'}`} />
            <span>{isOnline ? `Online · ${health.chunks_indexed} policy chunks` : 'Backend offline'}</span>
            {isOnline && <span className="mode-pill">{providerLabel}</span>}
          </div>
        </div>
      </div>

      <div className="topbar-actions">
        <button className="btn-ghost" onClick={onOpenKb} title="Inspect indexed knowledge base">
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" />
            <path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" />
          </svg>
          <span>Knowledge Base</span>
        </button>
        {hasMessages && (
          <button className="btn-secondary" onClick={onNewChat}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
              <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
              <path d="M3 3v5h5" />
            </svg>
            <span>New Chat</span>
          </button>
        )}
      </div>
    </header>
  );
}
