/**
 * Antigravity Reactive State Store & API Client
 * Modular Flux/Zustand-style client state container managing Auth, Architecture Telemetry,
 * Vector RAG Stats, and Persistent Background Research Jobs.
 */
(function (global) {
  'use strict';

  const initialState = {
    authenticated: false,
    user: null,
    authMode: 'guest',
    oauthProviders: {
      google: { configured: false },
      github: { configured: false },
    },
    storageInfo: {
      backend: 'sqlite_multitenant_wal',
      isolation_mode: 'Physical per-user SQLite files (WAL)',
    },
    vectorStats: {
      engine: 'ChromaDB (all-MiniLM-L6-v2 ONNX)',
      total_chunks: 0,
      status: 'ready',
    },
    jobs: [],
  };

  class AntigravityStore {
    constructor() {
      this.state = JSON.parse(JSON.stringify(initialState));
      this._listeners = new Set();
    }

    getState() {
      return this.state;
    }

    setState(partial) {
      this.state = Object.assign({}, this.state, partial);
      this._listeners.forEach((fn) => {
        try {
          fn(this.state);
        } catch (err) {
          console.debug('[Store Listener Error]', err);
        }
      });
    }

    subscribe(fn) {
      this._listeners.add(fn);
      return () => this._listeners.delete(fn);
    }

    async fetchJson(url, options = {}) {
      const opts = Object.assign({ credentials: 'same-origin' }, options);
      opts.headers = Object.assign({}, options.headers || {});
      const resp = await fetch(url, opts);
      const data = await resp.json();
      return { resp, data };
    }

    async refreshAuthSession() {
      try {
        const [{ data: meData }, { data: provData }] = await Promise.all([
          this.fetchJson('/api/auth/me'),
          this.fetchJson('/api/auth/providers'),
        ]);

        this.setState({
          authenticated: Boolean(meData.authenticated),
          user: meData.user || null,
          authMode: meData.auth_mode || 'guest',
          oauthProviders: provData || this.state.oauthProviders,
        });
        return this.state;
      } catch (err) {
        console.debug('[Store] refreshAuthSession error:', err);
        return this.state;
      }
    }

    async refreshSystemStatus() {
      try {
        const { data } = await this.fetchJson('/api/status');
        this.setState({
          storageInfo: data.storage || this.state.storageInfo,
          vectorStats: data.rag || this.state.vectorStats,
        });
        return data;
      } catch (err) {
        console.debug('[Store] refreshSystemStatus error:', err);
        return null;
      }
    }

    async refreshJobs() {
      try {
        const { data } = await this.fetchJson('/api/jobs');
        const jobs = data.jobs || [];
        this.setState({ jobs });
        return jobs;
      } catch (err) {
        console.debug('[Store] refreshJobs error:', err);
        return [];
      }
    }
  }

  global.AntigravityStore = new AntigravityStore();
})(window);
