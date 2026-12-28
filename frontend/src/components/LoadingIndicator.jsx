import React from 'react';

export default function LoadingIndicator() {
  return (
    <div className="msg-row assistant">
      <div className="avatar-bot" aria-hidden="true">FB</div>
      <div className="msg-bubble assistant-bubble loading-bubble">
        <div className="typing-dots" aria-label="Retrieving sources and generating answer">
          <span />
          <span />
          <span />
        </div>
        <span className="loading-text">Searching FinBase policy PDFs & verifying citations…</span>
      </div>
    </div>
  );
}
