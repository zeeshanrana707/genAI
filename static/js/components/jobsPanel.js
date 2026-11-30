/**
 * Persistent Background Research Job Queue UI Component
 * Displays queued, active, completed, and cancelled background jobs stored per-tenant
 * and allows queuing async jobs, cancelling running tasks, or reconnecting live streams.
 */
(function (global) {
  'use strict';

  let jobsPollTimer = null;

  function openJobsModal() {
    const modal = document.getElementById('jobsQueueModal');
    if (!modal) return;
    modal.classList.remove('hidden');
    refreshJobsList();
    if (!jobsPollTimer) {
      jobsPollTimer = setInterval(refreshJobsList, 3000);
    }
  }

  function closeJobsModal() {
    const modal = document.getElementById('jobsQueueModal');
    if (modal) modal.classList.add('hidden');
    if (jobsPollTimer) {
      clearInterval(jobsPollTimer);
      jobsPollTimer = null;
    }
  }

  async function refreshJobsList() {
    const jobs = await global.AntigravityStore.refreshJobs();
    renderJobsModalList(jobs);
    renderSidebarJobsBadge(jobs);
  }

  function renderSidebarJobsBadge(jobs) {
    const badge = document.getElementById('sidebarJobsCountBadge');
    if (!badge) return;
    const activeCount = (jobs || []).filter((j) => j.status === 'queued' || j.status === 'running').length;
    if (activeCount > 0) {
      badge.innerText = `${activeCount} running`;
      badge.className = 'text-[9px] font-mono px-1.5 py-0.5 rounded bg-cyan-500/20 text-cyan-300 font-bold animate-pulse';
    } else {
      badge.innerText = `${(jobs || []).length} total`;
      badge.className = 'text-[9px] font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-400';
    }
  }

  function renderJobsModalList(jobs) {
    const list = document.getElementById('jobsModalList');
    if (!list) return;

    if (!jobs || !jobs.length) {
      list.innerHTML = `
        <div class="text-xs text-pplx-muted p-6 text-center border border-dashed border-pplx-border rounded-xl">
          No background research jobs recorded yet for this account. Submit any prompt or click "Queue Async" to dispatch work to the background worker pool.
        </div>
      `;
      return;
    }

    list.innerHTML = jobs.map((job) => {
      const statusColors = {
        queued: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
        running: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30 animate-pulse',
        completed: 'bg-emerald-500/15 text-emerald-400 border-emerald-500/30',
        failed: 'bg-red-500/15 text-red-400 border-red-500/30',
        cancelled: 'bg-slate-800 text-slate-400 border-slate-700',
      };
      const cls = statusColors[job.status] || statusColors.queued;
      const pct = job.progress || 0;
      const isRunning = job.status === 'queued' || job.status === 'running';

      return `
        <div class="p-3.5 rounded-xl bg-pplx-bg border border-pplx-border space-y-2">
          <div class="flex items-start justify-between gap-2">
            <div class="min-w-0 flex-1">
              <div class="text-xs font-semibold text-white truncate" title="${global.escapeHtml(job.prompt)}">${global.escapeHtml(job.prompt)}</div>
              <div class="text-[10px] font-mono text-pplx-muted mt-0.5">
                <span>ID: ${global.escapeHtml(job.job_id)}</span>
                <span class="mx-1">•</span>
                <span>Stage: ${global.escapeHtml(job.current_stage || job.status)}</span>
              </div>
            </div>
            <span class="text-[10px] font-mono px-2 py-0.5 rounded-full border uppercase font-bold flex-shrink-0 ${cls}">${global.escapeHtml(job.status)}</span>
          </div>

          <div class="w-full bg-slate-800/70 h-1.5 rounded-full overflow-hidden">
            <div class="h-full bg-gradient-to-r from-cyan-400 to-blue-500 transition-all duration-300" style="width: ${pct}%"></div>
          </div>

          <div class="flex items-center justify-between text-[10px] font-mono pt-1">
            <span class="text-slate-400">${pct}% complete • Mode: ${global.escapeHtml(job.mode || 'auto')}</span>
            <div class="flex items-center space-x-2">
              ${isRunning ? `<button type="button" onclick="cancelBackgroundJob('${job.job_id}')" class="px-2 py-0.5 rounded bg-red-950/50 hover:bg-red-900/60 border border-red-500/40 text-red-300 cursor-pointer">Cancel</button>` : ''}
              ${job.session_id ? `<button type="button" onclick="openJobSession('${job.session_id}')" class="px-2 py-0.5 rounded bg-cyan-500/15 hover:bg-cyan-500/25 border border-cyan-500/30 text-cyan-300 cursor-pointer">Open Thread ↗</button>` : ''}
            </div>
          </div>
        </div>
      `;
    }).join('');
  }

  async function submitCurrentPromptAsBackgroundJob() {
    const input = document.getElementById('promptInput');
    const prompt = (input ? input.value : '').trim();
    if (!prompt) {
      openJobsModal();
      return;
    }

    const modeToSend = global.isDeepResearchActive ? (global.activeFocusMode || 'academic') : 'simple';
    const selectedIds = global.selectedPaperIds ? Array.from(global.selectedPaperIds) : [];

    try {
      const { resp, data } = await global.AntigravityStore.fetchJson('/api/jobs/submit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt,
          mode: modeToSend,
          session_id: global.sessionId || null,
          paper_ids: selectedIds.length ? selectedIds : null,
        }),
      });
      if (resp.ok && data.success) {
        if (input) {
          input.value = '';
          if (typeof global.autoResizePromptInput === 'function') global.autoResizePromptInput();
        }
        openJobsModal();
      } else {
        alert(data.error || 'Failed to queue background job.');
      }
    } catch (err) {
      alert('Failed to queue job: ' + err.message);
    }
  }

  async function cancelBackgroundJob(jobId) {
    try {
      await global.AntigravityStore.fetchJson(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: 'POST',
      });
      refreshJobsList();
    } catch (err) {
      console.error('Cancel job error:', err);
    }
  }

  async function openJobSession(targetSessionId) {
    closeJobsModal();
    if (typeof global.switchSession === 'function') {
      await global.switchSession(targetSessionId);
    }
  }

  Object.assign(global, {
    openJobsModal,
    closeJobsModal,
    refreshJobsList,
    submitCurrentPromptAsBackgroundJob,
    cancelBackgroundJob,
    openJobSession,
  });
})(window);
