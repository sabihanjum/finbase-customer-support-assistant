import React from 'react';

const CATEGORY_META = {
  fixed_deposits_wealth: { icon: '📈', desc: 'Rates, tenures, TDS & wealth' },
  payments_upi: { icon: '⚡', desc: 'Limits, reversals & disputes' },
  credit_cards: { icon: '💳', desc: 'Fees, cashback & lounges' },
  savings_banking: { icon: '🏦', desc: 'Zero balance, slabs & ATM' },
  personal_loans: { icon: '🧾', desc: 'Eligibility, EMI & foreclosure' },
  kyc_security: { icon: '🛡️', desc: 'Video KYC, OVDs & fraud' },
  unsupported: { icon: '🧪', desc: 'Verify safe abstention' },
};

export default function SuggestedQuestions({ suggestions, onSelect }) {
  return (
    <section className="welcome">
      <div className="welcome-badge">RAG-Grounded Financial Support</div>
      <h2 className="welcome-title">How can we help you today?</h2>
      <p className="welcome-copy">
        Ask about FinBase policies across six verified knowledge-base documents. Every answer is
        grounded in retrieved clauses with traceable document, section, and page citations.
      </p>

      <div className="suggestion-grid">
        {suggestions.map((item, idx) => {
          const meta = CATEGORY_META[item.category] || { icon: '💬', desc: item.label };
          return (
            <button
              key={idx}
              className={`suggestion-card ${item.category === 'unsupported' ? 'suggestion-test' : ''}`}
              onClick={() => onSelect(item.question)}
            >
              <div className="suggestion-head">
                <span className="suggestion-icon" aria-hidden="true">{meta.icon}</span>
                <span className="suggestion-label">{item.label}</span>
              </div>
              <p className="suggestion-q">{item.question}</p>
              <span className="suggestion-desc">{meta.desc}</span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
