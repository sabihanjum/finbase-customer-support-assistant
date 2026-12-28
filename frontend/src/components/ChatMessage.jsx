import React from 'react';
import SourceReferences from './SourceReferences.jsx';

function formatText(text) {
  return text.split('\n').map((line, i) => {
    const trimmed = line.trim();
    if (!trimmed) return <div key={i} className="msg-spacer" />;
    if (trimmed.startsWith('• ') || trimmed.startsWith('- ')) {
      return (
        <div key={i} className="msg-bullet">
          <span className="bullet-dot">•</span>
          <span>{trimmed.slice(2)}</span>
        </div>
      );
    }
    return <p key={i} className="msg-para">{trimmed}</p>;
  });
}

function getConfidenceLabel(score) {
  if (score >= 0.72) return { label: 'High confidence', cls: 'conf-high' };
  if (score >= 0.48) return { label: 'Medium confidence', cls: 'conf-med' };
  return { label: 'Low confidence', cls: 'conf-low' };
}

export default function ChatMessage({ message }) {
  const isUser = message.role === 'user';

  if (isUser) {
    return (
      <div className="msg-row user">
        <div className="msg-bubble user-bubble">
          <p className="msg-para">{message.content}</p>
        </div>
      </div>
    );
  }

  const conf = getConfidenceLabel(message.confidence || 0);

  return (
    <div className="msg-row assistant">
      <div className="avatar-bot" aria-hidden="true">FB</div>
      <div className="msg-bubble assistant-bubble">
        <div className="msg-badges">
          {message.abstained ? (
            <span className="badge badge-warn">Not in Knowledge Base</span>
          ) : message.grounded ? (
            <span className="badge badge-ok">Grounded Answer</span>
          ) : null}

          {!message.abstained && (
            <span className={`badge ${conf.cls}`}>
              {conf.label} ({Math.round((message.confidence || 0) * 100)}%)
            </span>
          )}

          {message.latency_ms ? (
            <span className="meta-latency">{Math.round(message.latency_ms)} ms</span>
          ) : null}
        </div>

        {message.rewritten_query && (
          <div className="rewritten-note">
            <strong>Follow-up resolved:</strong> “{message.rewritten_query}”
          </div>
        )}

        <div className="msg-body">{formatText(message.content)}</div>

        {message.notice && (
          <div className="mode-notice">{message.notice}</div>
        )}

        {!message.abstained && <SourceReferences sources={message.sources} />}
      </div>
    </div>
  );
}
