/**
 * ZenithRAI Embeddable Chat Widget
 * -------------------------------------------------------------
 * Ultra-lightweight, zero-dependency, Shadow-DOM encapsulated
 * interactive chat widget with real-time SSE token streaming,
 * domain whitelisting compatibility, and multi-tenant scoping.
 */
(function () {
    'use strict';

    if (window.__ZENITH_WIDGET_INITIALIZED__) return;
    window.__ZENITH_WIDGET_INITIALIZED__ = true;

    // 1. Resolve Script Tag & Configuration
    const currentScript = document.currentScript || (function () {
        const scripts = document.getElementsByTagName('script');
        for (let i = scripts.length - 1; i >= 0; i--) {
            if (scripts[i].src && scripts[i].src.includes('widget.js')) return scripts[i];
        }
        return scripts[scripts.length - 1];
    })();

    const tenantId = (currentScript && currentScript.getAttribute('data-tenant')) || 'nepal_ai_corp';
    const headerTitle = (currentScript && currentScript.getAttribute('data-title')) || 'AI Assistant';
    const brandColor = (currentScript && currentScript.getAttribute('data-color')) || '#135bec';
    const position = (currentScript && currentScript.getAttribute('data-position')) || 'bottom-right';

    let backendOrigin = (currentScript && currentScript.getAttribute('data-api')) || '';
    if (!backendOrigin && currentScript && currentScript.src) {
        try {
            backendOrigin = new URL(currentScript.src, window.location.href).origin;
        } catch (_) {
            backendOrigin = window.location.origin;
        }
    }
    if (!backendOrigin) {
        backendOrigin = window.location.origin;
    }

    // 2. Create Host & Shadow DOM
    const hostEl = document.createElement('div');
    hostEl.id = 'zenith-chat-widget-root';
    document.body.appendChild(hostEl);
    const shadow = hostEl.attachShadow({ mode: 'open' });

    // 3. Stylesheet (Encapsulated)
    const styleEl = document.createElement('style');
    const isLeft = position === 'bottom-left';

    styleEl.textContent = `
        :host {
            --widget-primary: ${brandColor};
            --widget-bg: #0f172a;
            --widget-card: #1e293b;
            --widget-border: #334155;
            --widget-text: #f8fafc;
            --widget-muted: #94a3b8;
            --widget-font: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            all: initial;
            font-family: var(--widget-font);
        }

        *, *::before, *::after {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            font-family: var(--widget-font);
        }

        /* Floating Action Button */
        .zenith-fab {
            position: fixed;
            bottom: 24px;
            ${isLeft ? 'left: 24px;' : 'right: 24px;'}
            width: 58px;
            height: 58px;
            border-radius: 50%;
            background: linear-gradient(135deg, var(--widget-primary), #2563eb);
            color: #ffffff;
            border: none;
            cursor: pointer;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.35), 0 0 0 1px rgba(255, 255, 255, 0.15);
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 2147483647;
            transition: transform 0.22s cubic-bezier(0.34, 1.56, 0.64, 1), box-shadow 0.2s ease;
            outline: none;
        }

        .zenith-fab:hover {
            transform: scale(1.08);
            box-shadow: 0 14px 32px rgba(19, 91, 236, 0.45), 0 0 0 1px rgba(255, 255, 255, 0.25);
        }

        .zenith-fab:active {
            transform: scale(0.95);
        }

        .zenith-fab svg {
            width: 26px;
            height: 26px;
            fill: none;
            stroke: currentColor;
            stroke-width: 2.2;
            stroke-linecap: round;
            stroke-linejoin: round;
            transition: transform 0.2s ease;
        }

        /* Chat Window Container */
        .zenith-chat-window {
            position: fixed;
            bottom: 94px;
            ${isLeft ? 'left: 24px;' : 'right: 24px;'}
            width: 380px;
            height: 560px;
            max-height: calc(100vh - 120px);
            max-width: calc(100vw - 32px);
            background: var(--widget-bg);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 18px;
            box-shadow: 0 24px 50px rgba(0, 0, 0, 0.5), 0 4px 12px rgba(0, 0, 0, 0.2);
            display: flex;
            flex-direction: column;
            overflow: hidden;
            z-index: 2147483646;
            opacity: 0;
            pointer-events: none;
            transform: translateY(16px) scale(0.96);
            transition: opacity 0.24s cubic-bezier(0.16, 1, 0.3, 1), transform 0.24s cubic-bezier(0.16, 1, 0.3, 1);
        }

        .zenith-chat-window.open {
            opacity: 1;
            pointer-events: all;
            transform: translateY(0) scale(1);
        }

        /* Header Bar */
        .zenith-header {
            background: var(--widget-card);
            padding: 14px 18px;
            border-bottom: 1px solid var(--widget-border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            user-select: none;
        }

        .zenith-header-info {
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .zenith-avatar {
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: linear-gradient(135deg, var(--widget-primary), #3b82f6);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-size: 16px;
            font-weight: 700;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.2);
        }

        .zenith-title-block {
            display: flex;
            flex-direction: column;
        }

        .zenith-title {
            color: var(--widget-text);
            font-size: 14px;
            font-weight: 700;
            letter-spacing: -0.01em;
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .zenith-status-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10b981;
            box-shadow: 0 0 6px #10b981;
            animation: widgetPulse 2s infinite;
        }

        .zenith-subtitle {
            color: var(--widget-muted);
            font-size: 11px;
            font-weight: 500;
        }

        .zenith-close-btn {
            background: transparent;
            border: none;
            color: var(--widget-muted);
            cursor: pointer;
            padding: 6px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.15s ease;
        }

        .zenith-close-btn:hover {
            color: var(--widget-text);
            background: rgba(255, 255, 255, 0.08);
        }

        .zenith-close-btn svg {
            width: 18px;
            height: 18px;
            stroke: currentColor;
            stroke-width: 2.2;
            fill: none;
        }

        /* Message List */
        .zenith-messages {
            flex: 1;
            overflow-y: auto;
            padding: 16px;
            display: flex;
            flex-direction: column;
            gap: 12px;
            scroll-behavior: smooth;
        }

        .zenith-messages::-webkit-scrollbar {
            width: 5px;
        }
        .zenith-messages::-webkit-scrollbar-track {
            background: transparent;
        }
        .zenith-messages::-webkit-scrollbar-thumb {
            background: var(--widget-border);
            border-radius: 10px;
        }

        /* Message Bubbles */
        .zenith-msg {
            max-width: 84%;
            padding: 10px 14px;
            font-size: 13.5px;
            line-height: 1.5;
            word-wrap: break-word;
            animation: widgetFadeIn 0.2s ease-out;
        }

        .zenith-user-msg {
            align-self: flex-end;
            background: var(--widget-primary);
            color: #ffffff;
            border-radius: 16px 16px 3px 16px;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.2);
        }

        .zenith-bot-msg {
            align-self: flex-start;
            background: var(--widget-card);
            color: var(--widget-text);
            border: 1px solid var(--widget-border);
            border-radius: 16px 16px 16px 3px;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.15);
        }

        .zenith-bot-msg p {
            margin-bottom: 6px;
        }
        .zenith-bot-msg p:last-child {
            margin-bottom: 0;
        }

        .zenith-bot-msg code {
            background: rgba(0, 0, 0, 0.35);
            padding: 2px 5px;
            border-radius: 4px;
            font-family: monospace;
            font-size: 12px;
            color: #93c5fd;
        }

        .zenith-bot-msg pre {
            background: rgba(0, 0, 0, 0.4);
            padding: 8px 10px;
            border-radius: 6px;
            overflow-x: auto;
            margin: 6px 0;
        }

        .zenith-bot-msg pre code {
            background: transparent;
            padding: 0;
        }

        .zenith-bot-msg a {
            color: #60a5fa;
            text-decoration: underline;
        }

        /* Status / Thinking indicator */
        .zenith-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 11.5px;
            color: var(--widget-muted);
            margin-bottom: 6px;
            user-select: none;
        }

        .zenith-spinner {
            width: 12px;
            height: 12px;
            border: 2px solid var(--widget-primary);
            border-top-color: transparent;
            border-radius: 50%;
            animation: widgetSpin 0.8s linear infinite;
        }

        .zenith-cursor {
            color: var(--widget-primary);
            font-weight: 800;
            display: inline-block;
            animation: widgetBlink 0.8s infinite;
        }

        /* Input Area */
        .zenith-input-area {
            background: var(--widget-card);
            border-top: 1px solid var(--widget-border);
            padding: 12px 14px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        .zenith-input {
            flex: 1;
            background: var(--widget-bg);
            border: 1px solid var(--widget-border);
            border-radius: 10px;
            padding: 10px 14px;
            color: var(--widget-text);
            font-size: 13.5px;
            outline: none;
            transition: border-color 0.2s, box-shadow 0.2s;
        }

        .zenith-input:focus {
            border-color: var(--widget-primary);
            box-shadow: 0 0 0 2px rgba(19, 91, 236, 0.25);
        }

        .zenith-input::placeholder {
            color: #64748b;
        }

        .zenith-send-btn {
            width: 40px;
            height: 40px;
            border-radius: 10px;
            background: var(--widget-primary);
            color: #ffffff;
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.18s ease;
            outline: none;
            flex-shrink: 0;
        }

        .zenith-send-btn:hover:not(:disabled) {
            filter: brightness(1.12);
            transform: scale(1.04);
        }

        .zenith-send-btn:disabled {
            opacity: 0.45;
            cursor: not-allowed;
            transform: none;
        }

        .zenith-send-btn svg {
            width: 18px;
            height: 18px;
            fill: none;
            stroke: currentColor;
            stroke-width: 2.2;
            stroke-linecap: round;
            stroke-linejoin: round;
        }

        /* Branding Footer */
        .zenith-footer {
            text-align: center;
            padding: 4px 0 8px;
            background: var(--widget-card);
            font-size: 10px;
            color: #64748b;
            user-select: none;
        }

        /* Animations */
        @keyframes widgetFadeIn {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes widgetSpin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        @keyframes widgetBlink {
            0%, 100% { opacity: 1; }
            50% { opacity: 0; }
        }

        @keyframes widgetPulse {
            0%, 100% { transform: scale(1); opacity: 1; }
            50% { transform: scale(1.25); opacity: 0.7; }
        }

        /* Mobile Screen Adjustments */
        @media (max-width: 450px) {
            .zenith-chat-window {
                width: calc(100vw - 20px) !important;
                height: calc(100vh - 100px) !important;
                left: 10px !important;
                right: 10px !important;
                bottom: 84px !important;
                border-radius: 14px !important;
            }
            .zenith-fab {
                bottom: 16px;
                ${isLeft ? 'left: 16px;' : 'right: 16px;'}
            }
        }
    `;
    shadow.appendChild(styleEl);

    // 4. HTML Structure inside Shadow DOM
    const wrapper = document.createElement('div');
    wrapper.innerHTML = `
        <!-- Floating Action Button -->
        <button class="zenith-fab" id="zenith-fab" aria-label="Open chat assistant" title="${escapeAttr(headerTitle)}">
            <svg id="zenith-fab-chat-icon" viewBox="0 0 24 24">
                <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path>
            </svg>
            <svg id="zenith-fab-close-icon" viewBox="0 0 24 24" style="display: none;">
                <line x1="18" y1="6" x2="6" y2="18"></line>
                <line x1="6" y1="6" x2="18" y2="18"></line>
            </svg>
        </button>

        <!-- Chat Window -->
        <div class="zenith-chat-window" id="zenith-chat-window">
            <div class="zenith-header">
                <div class="zenith-header-info">
                    <div class="zenith-avatar">Z</div>
                    <div class="zenith-title-block">
                        <div class="zenith-title">
                            <span class="zenith-status-dot"></span>
                            <span>${escapeHtml(headerTitle)}</span>
                        </div>
                        <div class="zenith-subtitle">Tenant: ${escapeHtml(tenantId)}</div>
                    </div>
                </div>
                <button class="zenith-close-btn" id="zenith-close-btn" aria-label="Close chat window">
                    <svg viewBox="0 0 24 24">
                        <line x1="18" y1="6" x2="6" y2="18"></line>
                        <line x1="6" y1="6" x2="18" y2="18"></line>
                    </svg>
                </button>
            </div>

            <div class="zenith-messages" id="zenith-messages">
                <div class="zenith-msg zenith-bot-msg">
                    Hello! I'm your AI Assistant for <strong>${escapeHtml(tenantId)}</strong>. Ask me anything about your documents and knowledge base!
                </div>
            </div>

            <div class="zenith-input-area">
                <input type="text" class="zenith-input" id="zenith-input" placeholder="Type a message..." autocomplete="off">
                <button class="zenith-send-btn" id="zenith-send-btn" aria-label="Send query">
                    <svg viewBox="0 0 24 24">
                        <line x1="22" y1="2" x2="11" y2="13"></line>
                        <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
                    </svg>
                </button>
            </div>

            <div class="zenith-footer">
                Powered by ZenithRAI • Enterprise RAG
            </div>
        </div>
    `;
    shadow.appendChild(wrapper);

    // 5. DOM References inside Shadow DOM
    const fabBtn = shadow.getElementById('zenith-fab');
    const chatWindow = shadow.getElementById('zenith-chat-window');
    const closeBtn = shadow.getElementById('zenith-close-btn');
    const chatIcon = shadow.getElementById('zenith-fab-chat-icon');
    const closeIcon = shadow.getElementById('zenith-fab-close-icon');
    const messagesEl = shadow.getElementById('zenith-messages');
    const inputEl = shadow.getElementById('zenith-input');
    const sendBtn = shadow.getElementById('zenith-send-btn');

    let isOpen = false;
    let isGenerating = false;
    let activeSessionId = null;

    // 6. Toggle Open/Close
    function toggleChat(forceState) {
        isOpen = (forceState !== undefined) ? forceState : !isOpen;
        if (isOpen) {
            chatWindow.classList.add('open');
            chatIcon.style.display = 'none';
            closeIcon.style.display = 'block';
            setTimeout(() => inputEl.focus(), 150);
        } else {
            chatWindow.classList.remove('open');
            chatIcon.style.display = 'block';
            closeIcon.style.display = 'none';
        }
    }

    fabBtn.addEventListener('click', () => toggleChat());
    closeBtn.addEventListener('click', () => toggleChat(false));

    // 7. Send Query & Real-Time SSE Streaming
    async function handleSend() {
        const query = inputEl.value.trim();
        if (!query || isGenerating) return;

        // Render User Message
        const userMsg = document.createElement('div');
        userMsg.className = 'zenith-msg zenith-user-msg';
        userMsg.textContent = query;
        messagesEl.appendChild(userMsg);
        inputEl.value = '';
        scrollToBottom();

        // Render Bot Placeholder
        const botMsg = document.createElement('div');
        botMsg.className = 'zenith-msg zenith-bot-msg';
        botMsg.innerHTML = `
            <div class="zenith-status-pill">
                <span class="zenith-spinner"></span>
                <span class="zenith-status-text">Searching documents...</span>
            </div>
            <div class="zenith-bot-content"></div>
            <span class="zenith-cursor" style="display: none;">▍</span>
        `;
        messagesEl.appendChild(botMsg);
        scrollToBottom();

        const statusPill = botMsg.querySelector('.zenith-status-pill');
        const statusText = botMsg.querySelector('.zenith-status-text');
        const contentDiv = botMsg.querySelector('.zenith-bot-content');
        const cursor = botMsg.querySelector('.zenith-cursor');

        isGenerating = true;
        sendBtn.disabled = true;
        inputEl.disabled = true;

        let partialText = '';

        try {
            const streamUrl = `${backendOrigin.replace(/\/+$/, '')}/api/phase10/stream`;
            const payload = {
                query: query,
                tenant_id: tenantId,
                session_id: activeSessionId || undefined
            };

            const res = await fetch(streamUrl, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Tenant-ID': tenantId
                },
                credentials: 'include',
                body: JSON.stringify(payload)
            });

            if (res.status === 403) {
                const errData = await res.json().catch(() => ({}));
                if (statusPill) statusPill.remove();
                contentDiv.innerHTML = `<span style="color: #ef4444; font-weight: 600;">🔒 ${escapeHtml(errData.detail || 'Access Forbidden: This domain is not authorized to embed the assistant.')}</span>`;
                return;
            }

            if (res.status === 429) {
                if (statusPill) statusPill.remove();
                contentDiv.innerHTML = `<span style="color: #f59e0b; font-weight: 600;">⏳ Rate limit exceeded. Please wait a moment before trying again.</span>`;
                return;
            }

            if (!res.ok) {
                const errData = await res.json().catch(() => ({}));
                if (statusPill) statusPill.remove();
                contentDiv.innerHTML = `<span style="color: #ef4444; font-weight: 600;">⚠️ ${escapeHtml(errData.detail || 'Server error (' + res.status + ')')}</span>`;
                return;
            }

            if (res.body) {
                const reader = res.body.getReader();
                const decoder = new TextDecoder('utf-8');
                let buffer = '';

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    buffer += decoder.decode(value, { stream: true });
                    const events = buffer.split(/(?:\r?\n){2}/);
                    buffer = events.pop();

                    for (const rawBlock of events) {
                        if (!rawBlock.trim()) continue;

                        let eventType = 'message';
                        const dataLines = [];
                        const lines = rawBlock.split(/\r?\n/);
                        for (const line of lines) {
                            if (line.startsWith(':')) continue;
                            if (line.startsWith('event:')) {
                                eventType = line.slice(6).trim();
                            } else if (line.startsWith('data:')) {
                                dataLines.push(line.slice(5).replace(/^\s/, ''));
                            }
                        }

                        if (dataLines.length === 0) continue;
                        const joinedData = dataLines.join('\n');
                        let payload = {};
                        try {
                            payload = JSON.parse(joinedData);
                        } catch (_) {
                            payload = { text: joinedData };
                        }

                        if (eventType === 'status') {
                            if (statusText) {
                                const p = payload.phase;
                                if (p === 7) statusText.textContent = 'Optimizing query...';
                                else if (p === 8) statusText.textContent = 'Retrieving vector & keyword context...';
                                else if (p === 9) statusText.textContent = 'Ranking most relevant evidence...';
                                else if (p === 10) statusText.textContent = 'Synthesizing verified response...';
                                else if (payload.message) statusText.textContent = payload.message;
                            }
                        } else if (eventType === 'session') {
                            if (payload.session_id) activeSessionId = payload.session_id;
                        } else if (eventType === 'token') {
                            if (statusPill) statusPill.style.display = 'none';
                            if (cursor) cursor.style.display = 'inline';
                            const tok = payload.token || '';
                            if (tok) {
                                partialText += tok;
                                contentDiv.innerHTML = formatMarkdown(partialText);
                                scrollToBottom();
                            }
                        } else if (eventType === 'done') {
                            if (payload.session_id) activeSessionId = payload.session_id;
                            if (payload.answer) partialText = payload.answer;
                        } else if (eventType === 'error') {
                            throw new Error(payload.error || 'Stream error');
                        }
                    }
                }

                // Flush remaining decoder
                buffer += decoder.decode();
                if (buffer.trim()) {
                    try {
                        const finalMatch = buffer.match(/data:\s*(.+)/s);
                        if (finalMatch) {
                            const parsed = JSON.parse(finalMatch[1]);
                            if (parsed.answer) partialText = parsed.answer;
                        }
                    } catch (_) {}
                }
            }

            // Cleanup & Finalize
            if (statusPill) statusPill.remove();
            if (cursor) cursor.remove();
            contentDiv.innerHTML = formatMarkdown(partialText || 'Done.');
        } catch (err) {
            if (statusPill) statusPill.remove();
            if (cursor) cursor.remove();
            contentDiv.innerHTML = `<span style="color: #ef4444; font-weight: 600;">⚠️ Network error: ${escapeHtml(err.message)}</span>`;
        } finally {
            isGenerating = false;
            sendBtn.disabled = false;
            inputEl.disabled = false;
            scrollToBottom();
            inputEl.focus();
        }
    }

    inputEl.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
            e.preventDefault();
            handleSend();
        }
    });

    sendBtn.addEventListener('click', handleSend);

    function scrollToBottom() {
        messagesEl.scrollTop = messagesEl.scrollHeight;
    }

    // 8. Sanitization & Markdown Utilities
    function escapeHtml(str) {
        if (!str) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function escapeAttr(str) {
        if (!str) return '';
        return String(str).replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    }

    function formatMarkdown(text) {
        if (!text) return '';
        let escaped = escapeHtml(text);

        // Code blocks: ```code```
        escaped = escaped.replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>');

        // Inline code: `code`
        escaped = escaped.replace(/`([^`]+)`/g, '<code>$1</code>');

        // Bold: **text**
        escaped = escaped.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

        // Italic: *text*
        escaped = escaped.replace(/\*([^*]+)\*/g, '<em>$1</em>');

        // Markdown links: [title](url)
        escaped = escaped.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');

        // Citation tags: [EV-1], [EV-2]
        escaped = escaped.replace(/\[(EV-\d+)\]/gi, '<span style="background: rgba(19, 91, 236, 0.25); color: #93c5fd; padding: 1px 5px; border-radius: 4px; font-size: 11.5px; font-weight: 700; margin: 0 2px;">$1</span>');

        // Paragraph line breaks
        escaped = escaped.replace(/\n\n+/g, '</p><p>');
        escaped = escaped.replace(/\n/g, '<br>');

        return `<p>${escaped}</p>`;
    }
})();
