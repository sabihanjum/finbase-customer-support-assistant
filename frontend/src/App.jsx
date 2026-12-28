import React, { useEffect, useRef, useState } from 'react';
import Header from './components/Header.jsx';
import SuggestedQuestions from './components/SuggestedQuestions.jsx';
import ChatMessage from './components/ChatMessage.jsx';
import ChatInput from './components/ChatInput.jsx';
import LoadingIndicator from './components/LoadingIndicator.jsx';
import KbModal from './components/KbModal.jsx';
import {
  clearConversation,
  fetchHealth,
  fetchKbStats,
  fetchSuggestions,
  sendChatMessage,
} from './services/api.js';

function createSessionId() {
  return `sess_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

const FALLBACK_SUGGESTIONS = [
  { category: 'fixed_deposits_wealth', label: 'Fixed Deposits', question: 'What is the FD interest rate for senior citizens on a 1-year deposit?' },
  { category: 'payments_upi', label: 'UPI & Refunds', question: 'What happens when a UPI payment fails after the amount is debited?' },
  { category: 'credit_cards', label: 'Credit Cards', question: 'What are the annual fees and cashback benefits of the FinBase Neo and Luxe cards?' },
  { category: 'savings_banking', label: 'Savings Accounts', question: 'Is the FinBase digital savings account zero balance and what is its interest rate?' },
  { category: 'personal_loans', label: 'Personal Loans', question: 'What is the foreclosure charge if I close my personal loan within 18 months?' },
  { category: 'kyc_security', label: 'KYC & Security', question: 'What documents are required for Video KYC verification?' },
  { category: 'unsupported', label: 'Out of Scope Test', question: 'Does FinBase offer a home loan with a 30-year tenure?' },
];

export default function App() {
  const [conversationId, setConversationId] = useState(createSessionId);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [health, setHealth] = useState(null);
  const [kbStats, setKbStats] = useState(null);
  const [suggestions, setSuggestions] = useState(FALLBACK_SUGGESTIONS);
  const [categoryFilter, setCategoryFilter] = useState('');
  const [kbOpen, setKbOpen] = useState(false);

  const endRef = useRef(null);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => setHealth({ ready: false }));
    fetchSuggestions().then((data) => data?.length && setSuggestions(data)).catch(() => {});
    fetchKbStats().then(setKbStats).catch(() => {});
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, loading]);

  const handleOpenKb = async () => {
    setKbOpen(true);
    try {
      const fresh = await fetchKbStats();
      setKbStats(fresh);
    } catch {
      // keep existing stats if unavailable
    }
  };

  const handleNewChat = async () => {
    try {
      await clearConversation(conversationId);
    } catch {
      // ignore reset errors
    }
    setConversationId(createSessionId());
    setMessages([]);
    setError('');
  };

  const handleSend = async (question) => {
    setError('');
    const userMsg = { id: `u_${Date.now()}`, role: 'user', content: question };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const res = await sendChatMessage({
        question,
        conversationId,
        categoryFilter: categoryFilter || null,
      });
      if (res.conversation_id) setConversationId(res.conversation_id);
      setMessages((prev) => [
        ...prev,
        {
          id: `a_${Date.now()}`,
          role: 'assistant',
          content: res.answer,
          sources: res.sources || [],
          grounded: res.grounded,
          abstained: res.abstained,
          confidence: res.confidence,
          rewritten_query: res.rewritten_query,
          latency_ms: res.latency_ms,
          notice: res.notice,
        },
      ]);
    } catch (err) {
      setError(err.message || 'Unable to reach FinBase backend API.');
    } finally {
      setLoading(false);
    }
  };

  const categories = kbStats?.categories || [];

  return (
    <div className="app-shell">
      <Header
        health={health}
        hasMessages={messages.length > 0}
        onNewChat={handleNewChat}
        onOpenKb={handleOpenKb}
      />

      <main className="chat-viewport">
        <div className="chat-container">
          {messages.length === 0 ? (
            <SuggestedQuestions suggestions={suggestions} onSelect={handleSend} />
          ) : (
            <div className="messages-list">
              {messages.map((msg) => (
                <ChatMessage key={msg.id} message={msg} />
              ))}
              {loading && <LoadingIndicator />}
              <div ref={endRef} />
            </div>
          )}

          {error && (
            <div className="error-banner" role="alert">
              <span>{error}</span>
              <button onClick={() => setError('')} className="btn-dismiss">Dismiss</button>
            </div>
          )}
        </div>
      </main>

      <footer className="composer-dock">
        <div className="chat-container">
          <ChatInput
            onSend={handleSend}
            disabled={loading}
            categoryFilter={categoryFilter}
            onCategoryChange={setCategoryFilter}
            categories={categories}
          />
        </div>
      </footer>

      <KbModal open={kbOpen} stats={kbStats} onClose={() => setKbOpen(false)} />
    </div>
  );
}
