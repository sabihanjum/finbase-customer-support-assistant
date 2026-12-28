const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data?.detail) detail = data.detail;
    } catch {
      // keep default detail
    }
    throw new Error(detail);
  }
  return res.json();
}

export function fetchHealth() {
  return request('/api/health');
}

export function fetchKbStats() {
  return request('/api/kb/stats');
}

export function fetchSuggestions() {
  return request('/api/suggestions');
}

export function sendChatMessage({ question, conversationId, categoryFilter = null }) {
  return request('/api/chat', {
    method: 'POST',
    body: JSON.stringify({
      question,
      conversation_id: conversationId,
      category_filter: categoryFilter || null,
    }),
  });
}

export function clearConversation(conversationId) {
  return request(`/api/chat/${encodeURIComponent(conversationId)}`, {
    method: 'DELETE',
  });
}
