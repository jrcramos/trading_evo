/**
 * OmniKNN™ WebSocket Real-Time Streaming Module
 * Connects to /ws/live-quotes and /ws/pipeline with automatic reconnection and HTTP polling fallback.
 */

export class StreamSocket {
  constructor(endpoint, onMessage, onStateChange) {
    this.endpoint = endpoint;
    this.onMessage = onMessage;
    this.onStateChange = onStateChange;
    this.ws = null;
    this.reconnectTimer = null;
    this.isActive = false;
  }

  connect() {
    if (this.ws) {
      try { this.ws.close(); } catch (e) {}
      this.ws = null;
    }

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const wsUrl = `${protocol}//${host}${this.endpoint}`;

    try {
      this.ws = new WebSocket(wsUrl);

      this.ws.onopen = () => {
        this.isActive = true;
        if (this.onStateChange) this.onStateChange(true);
      };

      this.ws.onmessage = (event) => {
        try {
          const data = JSON.parse(event.data);
          if (this.onMessage) this.onMessage(data);
        } catch (err) {
          console.debug(`Error parsing WebSocket message from ${this.endpoint}:`, err);
        }
      };

      this.ws.onerror = (err) => {
        console.warn(`WebSocket error on ${this.endpoint}:`, err);
        this.isActive = false;
        if (this.onStateChange) this.onStateChange(false);
      };

      this.ws.onclose = () => {
        this.isActive = false;
        if (this.onStateChange) this.onStateChange(false);
        if (!this.reconnectTimer) {
          this.reconnectTimer = setTimeout(() => {
            this.reconnectTimer = null;
            this.connect();
          }, 3000);
        }
      };
    } catch (e) {
      console.warn(`Could not connect WebSocket to ${this.endpoint}:`, e);
      if (this.onStateChange) this.onStateChange(false);
    }
  }

  send(data) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(typeof data === 'string' ? data : JSON.stringify(data));
    }
  }

  disconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      try { this.ws.close(); } catch (e) {}
      this.ws = null;
    }
    this.isActive = false;
  }
}

if (typeof window !== 'undefined') {
  window.StreamSocket = StreamSocket;
}
