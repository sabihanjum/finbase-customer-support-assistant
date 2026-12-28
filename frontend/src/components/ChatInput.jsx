import React, { useState } from 'react';

export default function ChatInput({ onSend, disabled, categoryFilter, onCategoryChange, categories }) {
  const [value, setValue] = useState('');

  const handleSubmit = (e) => {
    e.preventDefault();
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setValue('');
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit(e);
    }
  };

  return (
    <div className="composer-wrap">
      <div className="filter-row">
        <span className="filter-label">Scope:</span>
        <select
          className="scope-select"
          value={categoryFilter}
          onChange={(e) => onCategoryChange(e.target.value)}
          disabled={disabled}
          aria-label="Filter knowledge base category"
        >
          <option value="">All 6 FinBase Documents (Hybrid Auto)</option>
          {categories.map((cat) => (
            <option key={cat.category} value={cat.category}>
              {cat.label} ({cat.file})
            </option>
          ))}
        </select>
      </div>

      <form className="composer" onSubmit={handleSubmit}>
        <textarea
          className="composer-input"
          rows={1}
          placeholder="Ask about Fixed Deposits, UPI refunds, Credit Cards, Savings, Loans, or KYC…"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={disabled}
          aria-label="Ask a financial question"
        />
        <button
          type="submit"
          className="btn-send"
          disabled={disabled || !value.trim()}
          aria-label="Send question"
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
            <line x1="22" y1="2" x2="11" y2="13" />
            <polygon points="22 2 15 22 11 13 2 9 22 2" />
          </svg>
          <span>Send</span>
        </button>
      </form>
      <p className="composer-hint">
        Answers are retrieved strictly from FinBase policy PDFs. Follow-up questions use session context.
      </p>
    </div>
  );
}
