import React, { useState, useEffect, useRef } from 'react';
import './App.css';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:8000';

function App() {
  const [question, setQuestion] = useState('');
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [topK, setTopK] = useState(5);
  const [showSources, setShowSources] = useState(true);
  const [streamingAnswer, setStreamingAnswer] = useState('');
  const messagesEndRef = useRef(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, streamingAnswer]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!question.trim()) return;

    const userMessage = { type: 'user', content: question };
    setMessages(prev => [...prev, userMessage]);
    setQuestion('');
    setLoading(true);
    setStreamingAnswer('');

    try {
      const response = await fetch(`${API_BASE_URL}/query`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          question: question,
          top_k: topK,
          stream: true
        }),
      });

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let fullAnswer = '';
      let sources = [];

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        const chunk = decoder.decode(value);
        const lines = chunk.split('\n');

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const data = JSON.parse(line.slice(6));
            
            if (data.type === 'token') {
              fullAnswer += data.content;
              setStreamingAnswer(fullAnswer);
            } else if (data.type === 'sources') {
              sources = data.content;
            }
          }
        }
      }

      const assistantMessage = {
        type: 'assistant',
        content: fullAnswer,
        sources: sources
      };

      setMessages(prev => [...prev, assistantMessage]);
      setStreamingAnswer('');
    } catch (error) {
      console.error('Error:', error);
      const errorMessage = {
        type: 'error',
        content: 'Failed to get response. Please try again.'
      };
      setMessages(prev => [...prev, errorMessage]);
    } finally {
      setLoading(false);
    }
  };

  const highlightCitations = (text) => {
    const citationRegex = /\[Source (\d+)\]/g;
    const parts = [];
    let lastIndex = 0;
    let match;

    while ((match = citationRegex.exec(text)) !== null) {
      if (match.index > lastIndex) {
        parts.push(text.substring(lastIndex, match.index));
      }
      parts.push(
        <span key={match.index} className="citation">
          [Source {match[1]}]
        </span>
      );
      lastIndex = match.index + match[0].length;
    }

    if (lastIndex < text.length) {
      parts.push(text.substring(lastIndex));
    }

    return parts;
  };

  return (
    <div className="App">
      <header className="app-header">
        <h1>⚖️ Legal Research Assistant</h1>
        <p>RAG-Powered Case Law Search</p>
      </header>

      <div className="main-container">
        <div className="sidebar">
          <div className="settings">
            <h3>Settings</h3>
            
            <label>
              Number of Sources
              <input
                type="range"
                min="1"
                max="10"
                value={topK}
                onChange={(e) => setTopK(parseInt(e.target.value))}
              />
              <span>{topK}</span>
            </label>

            <label>
              <input
                type="checkbox"
                checked={showSources}
                onChange={(e) => setShowSources(e.target.checked)}
              />
              Show Sources
            </label>
          </div>

          <div className="info">
            <h3>About</h3>
            <p>
              This system uses Retrieval-Augmented Generation to search
              Supreme Court opinions, SEC filings, and legal contracts.
            </p>
          </div>
        </div>

        <div className="chat-container">
          <div className="messages">
            {messages.length === 0 && (
              <div className="welcome">
                <h2>Welcome to Legal Research Assistant</h2>
                <p>Ask questions about legal documents and get cited answers.</p>
                <div className="example-questions">
                  <h3>Example questions:</h3>
                  <ul>
                    <li>What are the key holdings in Miranda v. Arizona?</li>
                    <li>Summarize recent Supreme Court decisions on privacy rights</li>
                    <li>What are common indemnification clauses in contracts?</li>
                  </ul>
                </div>
              </div>
            )}

            {messages.map((msg, idx) => (
              <div key={idx} className={`message ${msg.type}`}>
                <div className="message-content">
                  {msg.type === 'user' && <strong>You:</strong>}
                  {msg.type === 'assistant' && <strong>Assistant:</strong>}
                  {msg.type === 'error' && <strong>Error:</strong>}
                  
                  <div className="message-text">
                    {msg.type === 'assistant' ? highlightCitations(msg.content) : msg.content}
                  </div>

                  {msg.sources && showSources && (
                    <div className="sources">
                      <h4>Sources</h4>
                      {msg.sources.map((source, sidx) => (
                        <div key={sidx} className="source">
                          <div className="source-header">
                            <strong>Source {source.source_number}</strong>
                            <span className="score">Score: {source.score.toFixed(4)}</span>
                          </div>
                          <div className="source-info">
                            <div><strong>File:</strong> {source.filename}</div>
                            <div><strong>Chunk:</strong> {source.chunk_index}</div>
                          </div>
                          <div className="source-preview">
                            {source.text_preview}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}

            {streamingAnswer && (
              <div className="message assistant">
                <div className="message-content">
                  <strong>Assistant:</strong>
                  <div className="message-text streaming">
                    {highlightCitations(streamingAnswer)}
                    <span className="cursor">|</span>
                  </div>
                </div>
              </div>
            )}

            {loading && !streamingAnswer && (
              <div className="message assistant">
                <div className="message-content">
                  <strong>Assistant:</strong>
                  <div className="loading-indicator">
                    <span></span>
                    <span></span>
                    <span></span>
                  </div>
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>

          <form onSubmit={handleSubmit} className="input-form">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a legal question..."
              disabled={loading}
            />
            <button type="submit" disabled={loading || !question.trim()}>
              {loading ? 'Searching...' : 'Search'}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}

export default App;
