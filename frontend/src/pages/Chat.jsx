import { useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { Link } from 'react-router-dom';
import './Chat.css';

const MessageIcon = (
  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" stroke="currentColor" strokeWidth="1.7" strokeLinejoin="round" />
    <path d="M8 10h8M8 14h4" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" />
  </svg>
);

export default function Chat() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isTyping, setIsTyping] = useState(false);
  const [hasAnalysis, setHasAnalysis] = useState(false);
  const [sessionId, setSessionId] = useState(() => localStorage.getItem('resumeChatSessionId') || '');
  const messagesEndRef = useRef(null);

  useEffect(() => {
    // Check if analysis data exists in localStorage
    const analysisData = localStorage.getItem('resumeAnalysisData');
    setHasAnalysis(!!analysisData);

    // Add welcome message on mount
    if (messages.length === 0) {
      setMessages([
        {
          id: Date.now(),
          type: 'assistant',
          content: analysisData
            ? 'Hello! Ask me anything about the analyzed resume. I can only answer based on the resume content.'
            : 'No resume analysis found. Please analyze a resume first before starting a chat.',
        },
      ]);
    }
  }, []);

  useEffect(() => {
    if (sessionId) localStorage.setItem('resumeChatSessionId', sessionId);
    else localStorage.removeItem('resumeChatSessionId');
  }, [sessionId]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!input.trim() || isTyping || !hasAnalysis) return;

    const userMessage = {
      id: Date.now(),
      type: 'user',
      content: input.trim(),
    };

    setMessages((prev) => [...prev, userMessage]);
    setInput('');
    setIsTyping(true);

    try {
      const apiBase = import.meta.env.VITE_API_BASE || 'http://localhost:8000';
      const resp = await fetch(`${apiBase}/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ question: userMessage.content, session_id: sessionId || null }),
      });

      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || data?.error) {
        throw new Error(data?.error || `Request failed (${resp.status})`);
      }

      if (data?.session_id && data.session_id !== sessionId) {
        setSessionId(data.session_id);
      }

      const assistantMessage = {
        id: Date.now() + 1,
        type: 'assistant',
        content: data.answer || 'The resume does not contain information about this.',
      };

      setMessages((prev) => [...prev, assistantMessage]);
    } catch (e) {
      const errorMessage = {
        id: Date.now() + 1,
        type: 'assistant',
        content: `Error: ${e?.message || 'Failed to get response'}`,
      };
      setMessages((prev) => [...prev, errorMessage]);
    } finally {
      setIsTyping(false);
    }
  };

  const handleClear = () => {
    setMessages([
      {
        id: Date.now(),
        type: 'assistant',
        content: 'Chat cleared. Ask me anything about the analyzed resume.',
      },
    ]);
  };

  const handleClearAnalysis = () => {
    localStorage.removeItem('resumeAnalysisData');
    setHasAnalysis(false);
    setSessionId('');
    setMessages([
      {
        id: Date.now(),
        type: 'assistant',
        content: 'Analysis data cleared. Please analyze a resume before starting a new chat.',
      },
    ]);
  };

  return (
    <div className="page">
      <header className="topbar">
        <div className="container topbar-inner">
          <Link className="brand" to="/">
            <span className="brand-dot" aria-hidden="true" />
            AI Resume Screening Portal
          </Link>
          <div className="topbar-right">
            <Link to="/upload" className="nav-btn">
              Analyze
            </Link>
            <Link to="/chat" className="nav-btn nav-btn-active">
              Chat
            </Link>
          </div>
        </div>
      </header>

      <section className="hero">
        <div className="container">
          <div className="head">
            <div>
              <div className="eyebrow">Chat</div>
              <h1 className="h1">Ask About the Resume</h1>
              <p className="sub">
                Ask questions about the analyzed resume. Answers are based strictly on resume content—no hallucination.
              </p>
            </div>
          </div>

          <div className="chat-container">
            <motion.div
              className="chat-box"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.3 }}
            >
              <div className="chat-header">
                <div className="chat-header-left">
                  <div className="icon" aria-hidden="true">
                    {MessageIcon}
                  </div>
                  <div className="titles">
                    <div className="title">Resume Chat</div>
                    <div className="subtitle">Strict RAG-based Q&A</div>
                  </div>
                </div>
                <div className="chat-actions">
                  <button className="btn btn-ghost btn-sm" type="button" onClick={handleClear}>
                    Clear Chat
                  </button>
                  <button className="btn btn-ghost btn-sm" type="button" onClick={handleClearAnalysis}>
                    Clear Analysis
                  </button>
                </div>
              </div>

              <div className="messages">
                {messages.map((msg) => (
                  <motion.div
                    key={msg.id}
                    className={`message ${msg.type === 'user' ? 'message-user' : 'message-assistant'}`}
                    initial={{ opacity: 0, y: 5 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ duration: 0.2 }}
                  >
                    <div className="message-label">{msg.type === 'user' ? 'You' : 'AI'}</div>
                    <div className="message-content">{msg.content}</div>
                  </motion.div>
                ))}
                {isTyping && (
                  <motion.div
                    className="message message-assistant"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                  >
                    <div className="message-label">AI</div>
                    <div className="message-content typing-indicator">
                      <span></span>
                      <span></span>
                      <span></span>
                    </div>
                  </motion.div>
                )}
                <div ref={messagesEndRef} />
              </div>

              <form className="chat-input-form" onSubmit={handleSubmit}>
                <input
                  type="text"
                  className="chat-input"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder={hasAnalysis ? 'Ask a question about the resume...' : 'Analyze a resume first...'}
                  disabled={!hasAnalysis}
                />
                <motion.button
                  className="btn btn-primary"
                  type="submit"
                  disabled={!input.trim() || isTyping || !hasAnalysis}
                  whileHover={input.trim() && !isTyping && hasAnalysis ? { scale: 1.02 } : undefined}
                  whileTap={input.trim() && !isTyping && hasAnalysis ? { scale: 0.98 } : undefined}
                >
                  Send
                </motion.button>
              </form>
            </motion.div>

            <div className="info-cards">
              <div className="info-card">
                <div className="info-card-title">✅ Strict RAG</div>
                <div className="info-card-text">
                  Answers are based only on retrieved resume chunks. No hallucination or inference.
                </div>
              </div>
              <div className="info-card">
                <div className="info-card-title">🔍 Relevance Check</div>
                <div className="info-card-text">
                  Questions must match resume content with 35% minimum similarity to get an answer.
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <footer className="footer">
        <div className="container footer-inner">
          <Link className="link" to="/">
            Back to start
          </Link>
          <Link className="link" to="/upload">
            Go to Analyze
          </Link>
        </div>
      </footer>
    </div>
  );
}
