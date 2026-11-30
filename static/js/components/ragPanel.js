/**
 * Semantic Vector RAG Search Drawer Component (ChromaDB Powered)
 * Enables instant semantic similarity lookup across user's indexed PDF documents,
 * displays similarity confidence and page citations, and inserts passages into prompts.
 */
(function (global) {
  'use strict';

  function openRagSearchModal() {
    const modal = document.getElementById('ragSearchModal');
    if (!modal) return;
    modal.classList.remove('hidden');
    refreshRagStatsBadge();
    const input = document.getElementById('ragQueryInput');
    if (input) setTimeout(() => input.focus(), 50);
  }

  function closeRagSearchModal() {
    const modal = document.getElementById('ragSearchModal');
    if (modal) modal.classList.add('hidden');
  }

  async function refreshRagStatsBadge() {
    const status = await global.AntigravityStore.refreshSystemStatus();
    const el = document.getElementById('ragStatsSummary');
    const sidebarCount = document.getElementById('sidebarRagChunksBadge');
    const chunks = (status && status.rag && status.rag.total_chunks) || 0;
    const engine = (status && status.rag && status.rag.engine) || 'ChromaDB';
    if (el) {
      el.innerText = `${engine} • ${chunks} semantic chunk${chunks === 1 ? '' : 's'} indexed`;
    }
    if (sidebarCount) {
      sidebarCount.innerText = `${chunks} vecs`;
    }
  }

  async function runSemanticPaperSearch(e) {
    if (e) e.preventDefault();
    const input = document.getElementById('ragQueryInput');
    const resultsBox = document.getElementById('ragSearchResults');
    const btn = document.getElementById('ragSearchSubmitBtn');
    const query = (input ? input.value : '').trim();
    if (!query || !resultsBox) return;

    if (btn) {
      btn.disabled = true;
      btn.innerText = 'Searching...';
    }
    resultsBox.innerHTML = '<div class="text-xs font-mono text-cyan-400 py-4 text-center animate-pulse">Querying ChromaDB vector embeddings...</div>';

    try {
      const selectedIds = global.selectedPaperIds ? Array.from(global.selectedPaperIds) : null;
      const { resp, data } = await global.AntigravityStore.fetchJson('/api/papers/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          query,
          paper_ids: selectedIds && selectedIds.length ? selectedIds : null,
          top_k: 6,
        }),
      });

      if (!resp.ok || !data.success) {
        resultsBox.innerHTML = `<div class="text-xs text-red-400 p-3">${global.escapeHtml(data.error || 'Search failed.')}</div>`;
        return;
      }

      const hits = data.results || [];
      if (!hits.length) {
        resultsBox.innerHTML = `
          <div class="text-xs text-pplx-muted p-4 text-center border border-dashed border-pplx-border rounded-xl">
            No matching semantic passages found. Upload a PDF via the paperclip button first to populate your isolated ChromaDB vector store.
          </div>
        `;
        return;
      }

      global._lastRagHits = hits;
      resultsBox.innerHTML = hits.map((hit, idx) => {
        const pct = Math.round((hit.score || 0) * 100);
        const badgeColor = pct >= 55 ? 'text-emerald-400 bg-emerald-500/15 border-emerald-500/30' : 'text-cyan-400 bg-cyan-500/15 border-cyan-500/30';
        return `
          <div class="p-3 rounded-xl bg-pplx-bg border border-pplx-border space-y-2 hover:border-cyan-500/40 transition-all">
            <div class="flex items-center justify-between gap-2 text-[11px] font-mono">
              <div class="flex items-center space-x-2 min-w-0">
                <span>📑</span>
                <span class="font-bold text-slate-200 truncate">${global.escapeHtml(hit.filename)}</span>
                <span class="text-pplx-muted">Page ${hit.page}</span>
              </div>
              <span class="px-2 py-0.5 rounded-full border text-[10px] font-bold flex-shrink-0 ${badgeColor}">${pct}% match</span>
            </div>
            <p class="text-xs text-slate-300 leading-relaxed font-sans select-text">${global.escapeHtml(hit.text)}</p>
            <div class="flex justify-end">
              <button type="button" onclick="citeRagHitInPrompt(${idx})" class="px-2.5 py-1 rounded-lg bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/30 text-[11px] font-mono text-cyan-300 transition-all cursor-pointer">
                + Ground Prompt with Excerpt
              </button>
            </div>
          </div>
        `;
      }).join('');
    } catch (err) {
      resultsBox.innerHTML = `<div class="text-xs text-red-400 p-3">Semantic search error: ${global.escapeHtml(err.message)}</div>`;
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.innerText = 'Vector Search';
      }
    }
  }

  function citeRagHitInPrompt(idx) {
    const hit = (global._lastRagHits || [])[idx];
    const input = document.getElementById('promptInput');
    if (!hit || !input) return;
    const prefix = input.value.trim() ? input.value.trim() + '\n\n' : '';
    input.value = `${prefix}Analyze and verify this excerpt from "${hit.filename}" (Page ${hit.page}):\n"${hit.text}"`;
    if (typeof global.autoResizePromptInput === 'function') global.autoResizePromptInput();
    closeRagSearchModal();
    input.focus();
  }

  Object.assign(global, {
    openRagSearchModal,
    closeRagSearchModal,
    refreshRagStatsBadge,
    runSemanticPaperSearch,
    citeRagHitInPrompt,
  });
})(window);
