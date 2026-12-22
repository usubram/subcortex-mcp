/* subcortex-mcp Analytics Dashboard Frontend (Zero External Dependencies) */
(function () {
  "use strict";

  const state = {
    view: "overview",
    period: "7d",
    model: "",
    taskTag: "",
    sessionId: "",
    status: "",
    reworkOnly: false,
    search: "",
    whatIfModel: "",
    tsMetric: "savings",
    ledgerBy: "task_class",
    outcomeMetric: "commits",
    explorerTab: "calls",
    pageOffset: 0,
    pageLimit: 50,
    autoRefreshMs: 15000,
    refreshTimer: null,
    analytics: null,
    ledger: null,
    ledgerTaskGroups: {},
    outcomes: null,
    callsPage: null,
    capabilitiesLoaded: false,
  };

  const DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

  // --- Formatting Helpers ---
  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function fmtInt(n) {
    if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
    return Math.round(Number(n)).toLocaleString("en-US");
  }

  function fmtCompact(n) {
    if (n === null || n === undefined) return "—";
    const v = Number(n);
    if (v >= 1_000_000) return (v / 1_000_000).toFixed(2) + "M";
    if (v >= 10_000) return (v / 1_000).toFixed(1) + "k";
    return Math.round(v).toLocaleString("en-US");
  }

  function fmtUsd(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "$0.00";
    const num = Number(v);
    const abs = Math.abs(num);
    const sign = num < 0 ? "-" : "";
    if (abs >= 10) return sign + "$" + abs.toFixed(2);
    if (abs >= 0.1) return sign + "$" + abs.toFixed(3);
    return sign + "$" + abs.toFixed(4);
  }

  function fmtSignedUsd(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    const num = Number(v);
    if (num > 0) return "+" + fmtUsd(num);
    return fmtUsd(num);
  }

  function usdClass(v) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "val-muted";
    const num = Number(v);
    if (num > 0.00001) return "val-pos";
    if (num < -0.00001) return "val-neg";
    return "val-muted";
  }

  function fmtPct(ratio) {
    if (ratio === null || ratio === undefined) return "—";
    return (Number(ratio) * 100).toFixed(1) + "%";
  }

  function fmtBytes(bytes) {
    if (bytes === null || bytes === undefined) return "0 B";
    let v = Number(bytes);
    const units = ["B", "KiB", "MiB", "GiB"];
    for (let i = 0; i < units.length; i++) {
      if (v < 1024 || i === units.length - 1) {
        return i === 0 ? `${Math.round(v)} B` : `${v.toFixed(1)} ${units[i]}`;
      }
      v /= 1024;
    }
    return `${Math.round(bytes)} B`;
  }

  function fmtMs(ms) {
    if (ms === null || ms === undefined) return "—";
    const v = Number(ms);
    if (v >= 60_000) return (v / 60_000).toFixed(1) + "m";
    if (v >= 1_000) return (v / 1_000).toFixed(2) + "s";
    return Math.round(v) + " ms";
  }

  function fmtTimeShort(iso) {
    if (!iso) return "—";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso;
    const pad = (x) => String(x).padStart(2, "0");
    return `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())} ${pad(
      d.getUTCHours()
    )}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}`;
  }

  // What-if pricing override helper
  function getActivePricing() {
    const data = state.analytics;
    if (!data) return null;
    if (state.whatIfModel && data.pricing_table && data.pricing_table[state.whatIfModel]) {
      const p = data.pricing_table[state.whatIfModel];
      return {
        model: state.whatIfModel,
        input: p.input_per_1m_usd,
        output: p.output_per_1m_usd,
        isOverride: true,
      };
    }
    const ref = data.reference_pricing || { model: "ref", input_per_1m_usd: 3, output_per_1m_usd: 15 };
    return {
      model: ref.model,
      input: ref.input_per_1m_usd,
      output: ref.output_per_1m_usd,
      isOverride: false,
    };
  }

  function calcCost(promptTokens, completionTokens, recordedUsd) {
    const pricing = getActivePricing();
    if (!pricing || !pricing.isOverride) {
      return Number(recordedUsd || 0);
    }
    return (
      (Math.max(0, Number(promptTokens || 0)) / 1_000_000) * pricing.input +
      (Math.max(0, Number(completionTokens || 0)) / 1_000_000) * pricing.output
    );
  }

  function calcNetCostForAggregate(promptTokens, completionTokens, recordedGross, recordedNet) {
    const pricing = getActivePricing();
    if (!pricing || !pricing.isOverride) {
      return { gross: Number(recordedGross || 0), net: Number(recordedNet || 0) };
    }
    const gross = calcCost(promptTokens, completionTokens, recordedGross);
    const ratio = recordedGross > 0 ? Number(recordedNet || 0) / Number(recordedGross) : 1;
    return { gross, net: gross * Math.max(0, Math.min(1, ratio)) };
  }

  // --- Tooltip ---
  const tooltipEl = document.getElementById("chart-tooltip");
  function showTooltip(evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.classList.remove("hidden");
    const pad = 14;
    const rect = tooltipEl.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y + rect.height > window.innerHeight - 10) y = evt.clientY - rect.height - pad;
    tooltipEl.style.left = Math.max(8, x) + "px";
    tooltipEl.style.top = Math.max(8, y) + "px";
  }

  function hideTooltip() {
    tooltipEl.classList.add("hidden");
  }

  // --- Query String Builders ---
  function buildFilterParams(includePagination) {
    const params = new URLSearchParams();
    params.set("period", state.period);
    if (state.model) params.set("model", state.model);
    if (state.taskTag) params.set("task_tag", state.taskTag);
    if (state.sessionId) params.set("session_id", state.sessionId);
    if (state.status) params.set("status", state.status);
    if (state.reworkOnly) params.set("rework_only", "true");
    if (includePagination) {
      if (state.search) params.set("q", state.search);
      params.set("limit", String(state.pageLimit));
      params.set("offset", String(state.pageOffset));
    }
    return params.toString();
  }

  // --- Data Fetching ---
  function buildLedgerParams() {
    const params = new URLSearchParams();
    params.set("window", state.period);
    params.set("by", state.ledgerBy);
    if (state.sessionId) params.set("session_id", state.sessionId);
    return params.toString();
  }

  function buildOutcomesParams() {
    const params = new URLSearchParams();
    params.set("window", state.period === "session" ? "30d" : state.period);
    params.set("outcome", state.outcomeMetric);
    return params.toString();
  }

  async function fetchAll() {
    const errorEl = document.getElementById("error-banner");
    const dotEl = document.getElementById("live-dot");
    try {
      const [analyticsRes, callsRes, ledgerRes, outcomesRes] = await Promise.all([
        fetch("/api/analytics?" + buildFilterParams(false)),
        fetch("/api/calls?" + buildFilterParams(true)),
        fetch("/api/ledger?" + buildLedgerParams()),
        fetch("/api/outcomes?" + buildOutcomesParams()),
      ]);
      if (!analyticsRes.ok) throw new Error(`Analytics API error (${analyticsRes.status})`);
      if (!callsRes.ok) throw new Error(`Calls API error (${callsRes.status})`);
      state.analytics = await analyticsRes.json();
      state.callsPage = await callsRes.json();
      state.ledger = ledgerRes.ok ? await ledgerRes.json() : null;
      state.outcomes = outcomesRes.ok ? await outcomesRes.json() : null;

      errorEl.classList.add("hidden");
      dotEl.classList.remove("error");
      renderAll();
      document.getElementById("last-updated-label").textContent =
        "Last updated: " + new Date().toLocaleTimeString();
    } catch (err) {
      dotEl.classList.add("error");
      errorEl.textContent = "Failed to load telemetry: " + err.message;
      errorEl.classList.remove("hidden");
    }
  }

  async function fetchLedgerOnly() {
    try {
      const res = await fetch("/api/ledger?" + buildLedgerParams());
      if (!res.ok) throw new Error(`Ledger API error (${res.status})`);
      state.ledger = await res.json();
      renderOverviewVerdict();
      renderKPIs(state.analytics);
      renderLedgerView();
      renderTagTable(state.analytics);
    } catch (err) {
      const errorEl = document.getElementById("error-banner");
      errorEl.textContent = "Failed to load ledger: " + err.message;
      errorEl.classList.remove("hidden");
    }
  }

  async function fetchOutcomesOnly() {
    try {
      const res = await fetch("/api/outcomes?" + buildOutcomesParams());
      if (!res.ok) throw new Error(`Outcomes API error (${res.status})`);
      state.outcomes = await res.json();
      renderOutcomesView();
    } catch (err) {
      const errorEl = document.getElementById("error-banner");
      errorEl.textContent = "Failed to load outcomes: " + err.message;
      errorEl.classList.remove("hidden");
    }
  }

  async function fetchCallsOnly() {
    try {
      const res = await fetch("/api/calls?" + buildFilterParams(true));
      if (!res.ok) throw new Error(`Calls API error (${res.status})`);
      state.callsPage = await res.json();
      renderCallsTable();
    } catch (err) {
      const errorEl = document.getElementById("error-banner");
      errorEl.textContent = "Failed to load invocation log: " + err.message;
      errorEl.classList.remove("hidden");
    }
  }

  async function fetchCapabilities() {
    const container = document.getElementById("capabilities-content");
    container.innerHTML = '<p class="muted">Inspecting local hardware and inference backend...</p>';
    try {
      const res = await fetch("/api/capabilities");
      if (!res.ok) throw new Error(`Capabilities API error (${res.status})`);
      const caps = await res.json();
      state.capabilitiesLoaded = true;
      renderCapabilities(caps);
    } catch (err) {
      container.innerHTML = `<div class="error-banner">Failed to inspect capabilities: ${esc(
        err.message
      )}</div>`;
    }
  }

  async function openCallDetail(callId) {
    const drawer = document.getElementById("call-drawer");
    const backdrop = document.getElementById("drawer-backdrop");
    const body = document.getElementById("drawer-body");
    document.getElementById("drawer-title").textContent = `Invocation #${callId}`;
    document.getElementById("drawer-subtitle").textContent = "Loading details...";
    body.innerHTML = '<p class="muted">Loading...</p>';
    drawer.classList.remove("hidden");
    backdrop.classList.remove("hidden");

    try {
      const res = await fetch(`/api/calls/${encodeURIComponent(callId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const detail = await res.json();
      renderCallDetail(detail);
    } catch (err) {
      body.innerHTML = `<div class="error-banner">Could not load call #${esc(callId)}: ${esc(
        err.message
      )}</div>`;
    }
  }

  function closeDrawer() {
    document.getElementById("call-drawer").classList.add("hidden");
    document.getElementById("drawer-backdrop").classList.add("hidden");
  }

  // --- Render Orchestrator ---
  function renderAll() {
    const data = state.analytics;
    if (!data) return;

    document.getElementById("version-badge").textContent = "v" + (data.subcortex_version || "0.1.0");
    document.getElementById("db-path-label").textContent = data.db_path || "SQLite telemetry";
    document.getElementById("db-path-label").title = data.db_path || "";

    populateFilterOptions(data);
    renderOverviewVerdict();
    renderKPIs(data);
    renderOverviewToolMix(data);
    renderTimeseriesChart(data);
    renderHeatmap(data);
    renderTagTable(data);
    renderLedgerView();
    renderOutcomesView();
    renderModelTable(data);
    renderDiagnostics(data);
    renderCallsTable();
    renderSkipsTable(data);
    renderSessionsTable(data);

    // Update top nav badges
    const lt = state.ledger?.totals;
    const navLedger = document.getElementById("nav-ledger-badge");
    if (navLedger) {
      navLedger.textContent = lt && lt.calls > 0 ? fmtSignedUsd(lt.B1?.N) : "B1/B2";
    }
    const navOutcomes = document.getElementById("nav-outcomes-badge");
    if (navOutcomes) {
      navOutcomes.textContent = fmtInt((state.outcomes?.sessions || []).length);
    }
    const navActivity = document.getElementById("nav-activity-badge");
    if (navActivity) {
      navActivity.textContent = fmtInt(data.summary?.total_calls || 0);
    }

    const emptyBanner = document.getElementById("empty-state");
    if ((data.summary?.total_calls || 0) === 0 && (data.summary?.total_skips || 0) === 0) {
      emptyBanner.classList.remove("hidden");
    } else {
      emptyBanner.classList.add("hidden");
    }
  }

  function populateFilterOptions(data) {
    const opts = data.filter_options || { models: [], task_tags: [], sessions: [] };

    const syncSelect = (elId, values, currentVal, allLabel, formatter) => {
      const sel = document.getElementById(elId);
      const html =
        `<option value="">${esc(allLabel)}</option>` +
        values
          .map((v) => {
            const val = typeof v === "string" ? v : v.value;
            const label = formatter ? formatter(v) : val;
            return `<option value="${esc(val)}"${val === currentVal ? " selected" : ""}>${esc(
              label
            )}</option>`;
          })
          .join("");
      sel.innerHTML = html;
    };

    syncSelect("filter-model", opts.models || [], state.model, "All models");
    syncSelect("filter-tag", opts.task_tags || [], state.taskTag, "All task tags");
    syncSelect(
      "filter-session",
      (opts.sessions || []).map((s) => ({
        value: s.session_id,
        label: `${s.session_id.slice(0, 10)}… (${s.calls} calls${
          s.skips ? `, ${s.skips} skip${s.skips === 1 ? "" : "s"}` : ""
        })`,
      })),
      state.sessionId,
      "All sessions",
      (x) => x.label
    );

    // Pricing simulator dropdown
    const pricingTable = data.pricing_table || {};
    const refModel = data.reference_pricing?.model || "default";
    const whatIfSel = document.getElementById("whatif-model");
    const modelKeys = Object.keys(pricingTable);
    whatIfSel.innerHTML =
      `<option value="">Recorded (${esc(refModel)})</option>` +
      modelKeys
        .map(
          (k) =>
            `<option value="${esc(k)}"${k === state.whatIfModel ? " selected" : ""}>${esc(
              k
            )}</option>`
        )
        .join("");

    const active = getActivePricing();
    if (active) {
      document.getElementById(
        "pricing-rates-label"
      ).textContent = `$${active.input}/1M in · $${active.output}/1M out`;
    }
  }

  function renderOverviewVerdict() {
    const banner = document.getElementById("roi-verdict-banner");
    const pill = document.getElementById("verdict-pill");
    const head = document.getElementById("verdict-headline");
    const sub = document.getElementById("verdict-sub");
    if (!banner || !pill || !head || !sub) return;

    const ledger = state.ledger;
    const lt = ledger?.totals;
    const s = state.analytics?.summary || {};
    banner.classList.remove("positive", "warn", "negative");
    pill.classList.remove("positive", "warn", "negative", "neutral");

    if (!lt || !lt.calls) {
      pill.classList.add("neutral");
      pill.textContent = "AWAITING DATA";
      head.textContent = "No delegated calls recorded in this time window yet.";
      sub.textContent = "Use `ask` or `edit` via MCP, or switch the time range above to inspect historical ROI.";
      return;
    }

    const b1N = Number(lt.B1?.N || 0);
    const b1Tot = Number(lt.B1?.N_total_h1 || 0);
    const b2N = Number(lt.B2?.N || 0);
    const b1Model = ledger.baselines?.B1?.model || "frontier";
    const b2Model = ledger.baselines?.B2?.model || "worker";
    const succ = lt.success_rate !== null ? fmtPct(lt.success_rate) : "—";
    const lb95 = lt.success_lb95 !== null ? fmtPct(lt.success_lb95) : "—";
    const comp = s.context_compression_ratio ? `${s.context_compression_ratio}x offload` : "no file offload";

    if (b1Tot > 0 && b1N > 0) {
      banner.classList.add("positive");
      pill.classList.add("positive");
      pill.textContent = "NET POSITIVE ROI";
      head.textContent = `Saved ${fmtUsd(b1N)} vs ${b1Model} (tokens) · ${fmtSignedUsd(b1Tot)} fully loaded (incl. engineer time)`;
    } else if (b1N > 0) {
      banner.classList.add("warn");
      pill.classList.add("warn");
      pill.textContent = "TOKEN POSITIVE · TIME DRAG";
      head.textContent = `Saved ${fmtUsd(b1N)} in cloud tokens, but local wait time made fully loaded net ${fmtSignedUsd(b1Tot)}`;
    } else {
      banner.classList.add("negative");
      pill.classList.add("negative");
      pill.textContent = "NET NEGATIVE ROI";
      head.textContent = `Ledger net is ${fmtSignedUsd(b1N)} vs ${b1Model} (${fmtSignedUsd(b1Tot)} fully loaded) — check bloat or rework`;
    }

    const skips = s.total_skips || 0;
    sub.textContent =
      `${fmtInt(lt.calls)} calls · Verified success ${succ} (95% LB ${lb95}) · ` +
      `vs ${b2Model} (B2): ${fmtSignedUsd(b2N)} · ${comp} · ${fmtInt(lt.bloat_calls || 0)} bloat · ${fmtInt(skips)} skips`;
  }

  function renderKPIs(data) {
    const s = data.summary || {};
    const lt = state.ledger?.totals;
    const b1 = lt?.B1;
    const b2 = lt?.B2;
    const b1Model = state.ledger?.baselines?.B1?.model || getActivePricing()?.model || "ref";
    const b2Model = state.ledger?.baselines?.B2?.model || "B2";

    // Card 1: Ledger Net Token Savings (B1)
    const netVal = b1 ? Number(b1.N || 0) : Number(s.net_cost_avoided_usd || 0);
    const grossVal = b1 ? Number(b1.G || 0) : Number(s.gross_cost_avoided_usd || 0);
    const overVal = b1 ? Number(b1.O || 0) : Number(s.cloud_reingestion_cost_usd || 0);
    document.getElementById("kpi-pricing-tag").textContent = b1Model;
    const netEl = document.getElementById("kpi-net-savings");
    netEl.textContent = b1 ? fmtSignedUsd(netVal) : fmtUsd(netVal);
    netEl.className = "kpi-value " + (b1 ? usdClass(netVal) : "");
    document.getElementById("kpi-savings-sub").textContent =
      `Gross ${fmtUsd(grossVal)} · Overhead ${fmtUsd(overVal)} · vs ${b2Model}: ${b2 ? fmtSignedUsd(b2.N) : "—"}`;

    // Card 2: Fully Loaded Net (N + Theta, h=1)
    const loadedEl = document.getElementById("kpi-loaded-net");
    if (loadedEl) {
      const totH1 = b1 ? Number(b1.N_total_h1 || 0) : netVal;
      const thetaH1 = b1 ? Number(b1.theta_h1 || 0) : 0;
      const blkS = lt ? Number(lt.blocked_seconds || 0) : Number(s.total_latency_ms || 0) / 1000;
      loadedEl.textContent = b1 ? fmtSignedUsd(totH1) : "—";
      loadedEl.className = "kpi-value " + (b1 ? usdClass(totH1) : "");
      document.getElementById("kpi-theta-tag").textContent = b1 ? `Θ ${fmtSignedUsd(thetaH1)}` : "h=1";
      document.getElementById("kpi-loaded-sub").textContent =
        `Token N ${fmtSignedUsd(netVal)} · Time Θ ${fmtSignedUsd(thetaH1)} · Blocked ${blkS.toFixed(1)}s`;
    }

    // Card 3: Verified Success & Activity
    document.getElementById("kpi-sessions-tag").textContent = `${fmtInt(s.unique_sessions)} sessions`;
    document.getElementById("kpi-calls").textContent = fmtInt(lt ? lt.calls : s.total_calls);
    const succStr = lt && lt.success_rate !== null ? fmtPct(lt.success_rate) : fmtPct(s.success_rate);
    const lbStr = lt && lt.success_lb95 !== null ? fmtPct(lt.success_lb95) : "—";
    document.getElementById("kpi-calls-sub").textContent =
      `Success ${succStr} (LB95 ${lbStr}) · Bloat ${fmtInt(lt?.bloat_calls || 0)} · Skips ${fmtInt(s.total_skips || 0)}`;

    // Card 4: Context Offloaded & Speed
    document.getElementById("kpi-compression-tag").textContent = s.context_compression_ratio
      ? `${s.context_compression_ratio}x compress`
      : "no files";
    document.getElementById("kpi-bytes-saved").textContent = fmtBytes(s.bytes_saved_from_cloud);
    const tps =
      s.avg_tokens_per_sec !== null && s.avg_tokens_per_sec !== undefined
        ? `${s.avg_tokens_per_sec.toFixed(1)} tok/s`
        : "— tok/s";
    document.getElementById("kpi-bytes-sub").textContent =
      `${fmtCompact(s.total_tokens)} tok · p50 ${fmtMs(s.p50_latency_ms ?? s.avg_latency_ms)} · ${tps}`;
  }

  function renderOverviewToolMix(data) {
    const toolEl = document.getElementById("overview-tool-mix");
    const skipEl = document.getElementById("overview-skip-mix");
    const badgeEl = document.getElementById("overview-mcp-badge");
    if (!toolEl || !skipEl) return;

    const tools = data.tool_invocations || [];
    const totalEvents = tools.reduce((a, x) => a + (x.calls || 0), 0);
    if (badgeEl) badgeEl.textContent = `${fmtInt(totalEvents)} events`;

    if (!tools.length) {
      toolEl.innerHTML = '<p class="muted">No MCP tool events in this window yet.</p>';
    } else {
      const maxC = Math.max(1, ...tools.map((x) => x.calls));
      toolEl.innerHTML = tools
        .slice(0, 6)
        .map(
          (x) => `
          <div class="diag-item">
            <div class="diag-row">
              <span class="diag-name mono">${esc(x.tool_name)}</span>
              <span class="badge badge-blue">${fmtInt(x.calls)} · ${fmtMs(x.avg_latency_ms)}</span>
            </div>
            <div class="diag-bar-bg"><div class="diag-bar-fill" style="width:${(
              (x.calls / maxC) * 100
            ).toFixed(1)}%;background:var(--blue)"></div></div>
          </div>
        `
        )
        .join("");
    }

    const skips = data.skips?.by_reason || [];
    if (!skips.length) {
      skipEl.innerHTML = '<p class="muted">No skipped delegations recorded.</p>';
    } else {
      const maxS = Math.max(1, ...skips.map((x) => x.count));
      skipEl.innerHTML = skips
        .slice(0, 5)
        .map(
          (x) => `
          <div class="diag-item">
            <div class="diag-row">
              <span class="diag-name mono">${esc(x.reason_code)}</span>
              <span class="badge badge-indigo">${fmtInt(x.count)}</span>
            </div>
            <div class="diag-bar-bg"><div class="diag-bar-fill" style="width:${(
              (x.count / maxS) * 100
            ).toFixed(1)}%;background:var(--indigo)"></div></div>
          </div>
        `
        )
        .join("");
    }
  }

  // --- Time-Series Interactive SVG Chart ---
  function renderTimeseriesChart(data) {
    const series = data.timeseries || [];
    const container = document.getElementById("ts-chart-container");
    const legendEl = document.getElementById("ts-legend");
    const subEl = document.getElementById("ts-subtitle");

    const bucketMin = Math.round((data.bucket_seconds || 3600) / 60);
    const bucketLabel =
      bucketMin >= 1440
        ? `${Math.round(bucketMin / 1440)}d buckets`
        : bucketMin >= 60
        ? `${Math.round(bucketMin / 60)}h buckets`
        : `${bucketMin}m buckets`;
    subEl.textContent = `${series.length} buckets (${bucketLabel}, UTC)`;

    if (!series.length) {
      legendEl.innerHTML = "";
      container.innerHTML = '<p class="muted" style="padding: 60px 0; text-align:center;">No time-series data in selected range.</p>';
      return;
    }

    const metric = state.tsMetric;
    const W = 820;
    const H = 245;
    const padL = 56;
    const padR = 16;
    const padT = 16;
    const padB = 30;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    let maxY = 0;
    const prepared = series.map((b) => {
      const c = calcNetCostForAggregate(
        b.prompt_tokens,
        b.completion_tokens,
        b.gross_cost_usd,
        b.net_cost_usd
      );
      const firstPass = Math.max(0, b.ok_calls - b.rework_calls);
      const reworkOk = Math.min(b.ok_calls, b.rework_calls);
      return {
        ...b,
        _firstPass: firstPass,
        _reworkOk: reworkOk,
        _grossCost: c.gross,
        _netCost: c.net,
      };
    });

    if (metric === "calls") {
      maxY = Math.max(1, ...prepared.map((b) => b.calls));
      legendEl.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--green)"></span>First-pass OK</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--amber)"></span>Rework</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--rose)"></span>Error / Timeout</span>`;
    } else if (metric === "savings") {
      maxY = Math.max(0.0001, ...prepared.map((b) => b._grossCost));
      legendEl.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--green)"></span>Net Savings ($)</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--amber)"></span>Rework / Gross Delta</span>`;
    } else if (metric === "tokens") {
      maxY = Math.max(10, ...prepared.map((b) => b.total_tokens));
      legendEl.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--blue)"></span>Prompt Tokens</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--cyan)"></span>Completion Tokens</span>`;
    } else if (metric === "context") {
      maxY = Math.max(100, ...prepared.map((b) => Math.max(b.bytes_read_locally, b.bytes_returned_to_cloud)));
      legendEl.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--indigo)"></span>Read Locally (Offloaded)</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--green)"></span>Returned to Cloud</span>`;
    } else if (metric === "latency") {
      maxY = Math.max(
        100,
        ...prepared.map((b) => Math.max(b.avg_latency_ms || 0, b.avg_ttft_ms || 0))
      );
      legendEl.innerHTML =
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--amber)"></span>Avg Latency (ms)</span>` +
        `<span class="legend-item"><span class="legend-swatch" style="background:var(--cyan)"></span>Avg TTFT (ms)</span>`;
    }

    const fmtY = (v) => {
      if (metric === "savings") return fmtUsd(v);
      if (metric === "context") return fmtBytes(v);
      if (metric === "latency") return fmtMs(v);
      return fmtCompact(v);
    };

    const yPos = (val) => padT + plotH - (Math.max(0, val) / maxY) * plotH;
    const stepX = plotW / prepared.length;
    const barW = Math.max(3, Math.min(28, stepX * 0.72));

    const parts = [];
    parts.push(`<svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">`);

    // Horizontal grid lines (4 steps)
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const val = maxY * (1 - frac);
      const y = padT + plotH * frac;
      parts.push(`<line class="chart-gridline" x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" />`);
      parts.push(
        `<text class="chart-axis-text" x="${padL - 8}" y="${y + 3.5}" text-anchor="end">${esc(
          fmtY(val)
        )}</text>`
      );
    }

    // Bars or lines
    if (metric === "latency") {
      const buildPolyline = (getter, color) => {
        const pts = [];
        prepared.forEach((b, idx) => {
          const val = getter(b);
          if (val !== null && val !== undefined) {
            const x = padL + idx * stepX + stepX / 2;
            pts.push(`${x.toFixed(1)},${yPos(val).toFixed(1)}`);
          }
        });
        if (pts.length >= 2) {
          parts.push(
            `<polyline fill="none" stroke="${color}" stroke-width="2.2" stroke-linejoin="round" points="${pts.join(
              " "
            )}" />`
          );
        }
        prepared.forEach((b, idx) => {
          const val = getter(b);
          if (val !== null && val !== undefined) {
            const x = padL + idx * stepX + stepX / 2;
            parts.push(`<circle cx="${x.toFixed(1)}" cy="${yPos(val).toFixed(1)}" r="3.2" fill="${color}" />`);
          }
        });
      };
      buildPolyline((b) => b.avg_latency_ms, "var(--amber)");
      buildPolyline((b) => b.avg_ttft_ms, "var(--cyan)");
    } else {
      prepared.forEach((b, idx) => {
        const x = padL + idx * stepX + (stepX - barW) / 2;
        if (metric === "calls") {
          let curY = padT + plotH;
          const segs = [
            { v: b._firstPass, c: "var(--green)" },
            { v: b._reworkOk, c: "var(--amber)" },
            { v: b.failed_calls, c: "var(--rose)" },
          ];
          segs.forEach((s) => {
            if (s.v > 0) {
              const h = (s.v / maxY) * plotH;
              curY -= h;
              parts.push(
                `<rect x="${x.toFixed(1)}" y="${curY.toFixed(1)}" width="${barW.toFixed(
                  1
                )}" height="${Math.max(1, h).toFixed(1)}" rx="2" fill="${s.c}" />`
              );
            }
          });
        } else if (metric === "savings") {
          const netH = (b._netCost / maxY) * plotH;
          const rwDelta = Math.max(0, b._grossCost - b._netCost);
          const rwH = (rwDelta / maxY) * plotH;
          let curY = padT + plotH;
          if (netH > 0) {
            curY -= netH;
            parts.push(
              `<rect x="${x.toFixed(1)}" y="${curY.toFixed(1)}" width="${barW.toFixed(
                1
              )}" height="${Math.max(1, netH).toFixed(1)}" rx="2" fill="var(--green)" />`
            );
          }
          if (rwH > 0) {
            curY -= rwH;
            parts.push(
              `<rect x="${x.toFixed(1)}" y="${curY.toFixed(1)}" width="${barW.toFixed(
                1
              )}" height="${Math.max(1, rwH).toFixed(1)}" rx="2" fill="var(--amber)" />`
            );
          }
        } else if (metric === "tokens") {
          let curY = padT + plotH;
          const pH = (b.prompt_tokens / maxY) * plotH;
          const cH = (b.completion_tokens / maxY) * plotH;
          if (pH > 0) {
            curY -= pH;
            parts.push(
              `<rect x="${x.toFixed(1)}" y="${curY.toFixed(1)}" width="${barW.toFixed(
                1
              )}" height="${Math.max(1, pH).toFixed(1)}" rx="2" fill="var(--blue)" />`
            );
          }
          if (cH > 0) {
            curY -= cH;
            parts.push(
              `<rect x="${x.toFixed(1)}" y="${curY.toFixed(1)}" width="${barW.toFixed(
                1
              )}" height="${Math.max(1, cH).toFixed(1)}" rx="2" fill="var(--cyan)" />`
            );
          }
        } else if (metric === "context") {
          const halfW = Math.max(2, barW / 2 - 1);
          const locH = (b.bytes_read_locally / maxY) * plotH;
          const retH = (b.bytes_returned_to_cloud / maxY) * plotH;
          if (locH > 0) {
            parts.push(
              `<rect x="${x.toFixed(1)}" y="${(padT + plotH - locH).toFixed(
                1
              )}" width="${halfW.toFixed(1)}" height="${Math.max(1, locH).toFixed(
                1
              )}" rx="1.5" fill="var(--indigo)" />`
            );
          }
          if (retH > 0) {
            parts.push(
              `<rect x="${(x + halfW + 1).toFixed(1)}" y="${(padT + plotH - retH).toFixed(
                1
              )}" width="${halfW.toFixed(1)}" height="${Math.max(1, retH).toFixed(
                1
              )}" rx="1.5" fill="var(--green)" />`
            );
          }
        }
      });
    }

    // X-axis tick labels (max ~8 ticks)
    const tickStep = Math.max(1, Math.ceil(prepared.length / 8));
    prepared.forEach((b, idx) => {
      if (idx % tickStep === 0 || idx === prepared.length - 1) {
        const cx = padL + idx * stepX + stepX / 2;
        parts.push(
          `<text class="chart-axis-text" x="${cx.toFixed(1)}" y="${H - 8}" text-anchor="middle">${esc(
            b.label
          )}</text>`
        );
      }
      // Invisible hover target column
      const hx = padL + idx * stepX;
      parts.push(
        `<rect class="chart-bar-hit" data-idx="${idx}" x="${hx.toFixed(
          1
        )}" y="${padT}" width="${stepX.toFixed(1)}" height="${plotH}" />`
      );
    });

    parts.push("</svg>");
    container.innerHTML = parts.join("");

    container.querySelectorAll(".chart-bar-hit").forEach((el) => {
      el.addEventListener("mousemove", (evt) => {
        const idx = Number(el.getAttribute("data-idx"));
        const b = prepared[idx];
        if (!b) return;
        const html = `
          <div class="tt-title">${esc(b.label)} UTC</div>
          <div class="tt-row"><span>Calls</span><strong>${fmtInt(b.calls)} (${fmtInt(b.ok_calls)} ok)</strong></div>
          <div class="tt-row"><span>Rework / Failed</span><strong>${fmtInt(b.rework_calls)} / ${fmtInt(b.failed_calls)}</strong></div>
          <div class="tt-row"><span>Net / Gross Saved</span><strong>${fmtUsd(b._netCost)} / ${fmtUsd(b._grossCost)}</strong></div>
          <div class="tt-row"><span>Tokens</span><strong>${fmtCompact(b.total_tokens)}</strong></div>
          <div class="tt-row"><span>Local → Cloud</span><strong>${fmtBytes(b.bytes_read_locally)} → ${fmtBytes(b.bytes_returned_to_cloud)}</strong></div>
          <div class="tt-row"><span>Avg Latency / TTFT</span><strong>${fmtMs(b.avg_latency_ms)} / ${fmtMs(b.avg_ttft_ms)}</strong></div>
        `;
        showTooltip(evt, html);
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  // --- Heatmap (7 days x 24 hours) ---
  function renderHeatmap(data) {
    const grid = data.activity_heatmap || [];
    const container = document.getElementById("heatmap-container");
    const peakEl = document.getElementById("heatmap-peak-badge");

    let maxCalls = 0;
    let peak = null;
    grid.forEach((row) => {
      row.forEach((cell) => {
        if (cell.calls > maxCalls) {
          maxCalls = cell.calls;
          peak = cell;
        }
      });
    });

    if (peak && maxCalls > 0) {
      peakEl.textContent = `Peak: ${DAY_NAMES[peak.day]} ${String(peak.hour).padStart(
        2,
        "0"
      )}:00 (${peak.calls})`;
    } else {
      peakEl.textContent = "Peak: —";
    }

    const html = ['<div class="heatmap-grid">'];
    html.push("<span></span>");
    for (let h = 0; h < 24; h++) {
      html.push(
        `<span class="heat-hour-label">${h % 3 === 0 ? String(h).padStart(2, "0") : ""}</span>`
      );
    }

    for (let d = 0; d < 7; d++) {
      html.push(`<span class="heat-day-label">${DAY_NAMES[d]}</span>`);
      const row = grid[d] || [];
      for (let h = 0; h < 24; h++) {
        const cell = row[h] || { day: d, hour: h, calls: 0, net_cost_usd: 0, tokens: 0 };
        let lvl = 0;
        if (cell.calls > 0 && maxCalls > 0) {
          const r = cell.calls / maxCalls;
          lvl = r >= 0.75 ? 4 : r >= 0.45 ? 3 : r >= 0.2 ? 2 : 1;
        }
        html.push(
          `<div class="heat-cell lvl-${lvl}" data-day="${d}" data-hour="${h}" data-calls="${
            cell.calls
          }" data-tokens="${cell.tokens}" data-cost="${cell.net_cost_usd}"></div>`
        );
      }
    }
    html.push("</div>");
    container.innerHTML = html.join("");

    container.querySelectorAll(".heat-cell").forEach((el) => {
      el.addEventListener("mousemove", (evt) => {
        const d = Number(el.getAttribute("data-day"));
        const h = Number(el.getAttribute("data-hour"));
        const calls = Number(el.getAttribute("data-calls"));
        const tokens = Number(el.getAttribute("data-tokens"));
        const cost = Number(el.getAttribute("data-cost"));
        showTooltip(
          evt,
          `
          <div class="tt-title">${DAY_NAMES[d]} ${String(h).padStart(2, "0")}:00–${String(h).padStart(
            2,
            "0"
          )}:59 UTC</div>
          <div class="tt-row"><span>Calls</span><strong>${fmtInt(calls)}</strong></div>
          <div class="tt-row"><span>Tokens</span><strong>${fmtCompact(tokens)}</strong></div>
          <div class="tt-row"><span>Net Saved</span><strong>${fmtUsd(cost)}</strong></div>
        `
        );
      });
      el.addEventListener("mouseleave", hideTooltip);
    });
  }

  // --- Task Class ROI Table (Analytics + Ledger B1/B2) ---
  function renderTagTable(data) {
    const tbody = document.querySelector("#tag-table tbody");
    const rows = data.by_task_tag || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="muted">No task class telemetry in this window yet.</td></tr>';
      return;
    }

    if (state.ledger && state.ledgerBy === "task_class") {
      const m = {};
      for (const g of state.ledger.groups || []) {
        m[g.key] = g;
      }
      state.ledgerTaskGroups = m;
    }
    const ledgerByTag = state.ledgerTaskGroups || {};

    const verdictBadge = (v, lg) => {
      if (lg && lg.B1) {
        if (lg.B1.N_total_h1 > 0 && lg.B1.N > 0) return '<span class="badge badge-green">Net Positive</span>';
        if (lg.B1.N > 0) return '<span class="badge badge-amber">Time Drag</span>';
        return '<span class="badge badge-rose">Net Negative</span>';
      }
      if (v === "high_roi") return '<span class="badge badge-green">High ROI</span>';
      if (v === "context_bloat") return '<span class="badge badge-rose">Context Bloat</span>';
      if (v === "low_quality") return '<span class="badge badge-rose">Low Quality</span>';
      if (v === "low_roi") return '<span class="badge badge-amber">Low ROI</span>';
      if (v === "high_rework") return '<span class="badge badge-amber">High Rework</span>';
      if (v === "unreliable") return '<span class="badge badge-rose">Unreliable</span>';
      return '<span class="badge badge-blue">Moderate</span>';
    };

    tbody.innerHTML = rows
      .map((r) => {
        const lg = ledgerByTag[r.task_tag] || null;
        const comp = r.context_compression_ratio ? `${r.context_compression_ratio}x` : "—";
        const succ = lg && lg.success_rate !== null ? fmtPct(lg.success_rate) : fmtPct(r.first_pass_yield);
        const lb95 = lg && lg.success_lb95 !== null ? ` <span class="muted">(${fmtPct(lg.success_lb95)})</span>` : "";
        const bloatStr = lg ? ` / ${fmtInt(lg.bloat_calls || 0)} bloat` : "";
        const b1N = lg ? lg.B1?.N : r.net_cost_avoided_usd;
        const b1Tot = lg ? lg.B1?.N_total_h1 : null;
        const b2N = lg ? lg.B2?.N : null;
        return `
          <tr class="clickable-row" data-tag="${esc(r.task_tag)}">
            <td><span class="mono">${esc(r.task_tag)}</span></td>
            <td class="num">${fmtInt(r.calls)}</td>
            <td class="num">${succ}${lb95}</td>
            <td class="num">${fmtPct(r.rework_rate)}${bloatStr}</td>
            <td class="num">${fmtBytes(r.bytes_read_locally)} <span class="muted">(${comp})</span></td>
            <td class="num mono ${usdClass(b1N)}">${fmtSignedUsd(b1N)}</td>
            <td class="num mono ${usdClass(b1Tot)}">${b1Tot !== null ? fmtSignedUsd(b1Tot) : "—"}</td>
            <td class="num mono ${usdClass(b2N)}">${b2N !== null ? fmtSignedUsd(b2N) : "—"}</td>
            <td>${verdictBadge(r.verdict, lg)}</td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr[data-tag]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const tag = tr.getAttribute("data-tag") || "";
        state.taskTag = state.taskTag === tag ? "" : tag;
        state.pageOffset = 0;
        fetchAll();
      });
    });
  }

  // --- View 2: Outcome Ledger ---
  function renderLedgerView() {
    const ledger = state.ledger;
    const b1El = document.getElementById("ledger-b1-waterfall");
    const b2El = document.getElementById("ledger-b2-waterfall");
    const tbody = document.querySelector("#ledger-groups-table tbody");
    const provEl = document.getElementById("ledger-provenance-grid");
    const assumpEl = document.getElementById("ledger-assumptions-list");
    if (!b1El || !b2El || !tbody) return;

    if (!ledger) {
      b1El.innerHTML = '<p class="muted">Ledger data unavailable.</p>';
      b2El.innerHTML = '<p class="muted">Ledger data unavailable.</p>';
      tbody.innerHTML = '<tr><td colspan="13" class="muted">No ledger rows available.</td></tr>';
      return;
    }

    const t = ledger.totals || {};
    const b1 = t.B1 || {};
    const b2 = t.B2 || {};
    const bm1 = ledger.baselines?.B1 || {};
    const bm2 = ledger.baselines?.B2 || {};

    document.getElementById("ledger-b1-meta").textContent =
      `${bm1.model || "frontier"} · $${bm1.input_per_1m ?? "?"}/1M in · $${bm1.output_per_1m ?? "?"}/1M out`;
    document.getElementById("ledger-b1-badge").textContent = fmtSignedUsd(b1.N_total_h1);
    document.getElementById("ledger-b2-meta").textContent =
      `${bm2.model || "worker"} · $${bm2.input_per_1m ?? "?"}/1M in · $${bm2.output_per_1m ?? "?"}/1M out`;
    document.getElementById("ledger-b2-badge").textContent = fmtSignedUsd(b2.N);

    const wfRow = (title, desc, val, opts = {}) => `
      <div class="waterfall-row ${opts.total ? "total-row" : ""}">
        <div class="waterfall-label">
          <span class="waterfall-title">${esc(title)}</span>
          <span class="waterfall-desc">${esc(desc)}</span>
        </div>
        <span class="waterfall-val ${opts.cls || usdClass(val)}">${opts.text ?? fmtSignedUsd(val)}</span>
      </div>
    `;

    b1El.innerHTML =
      wfRow("Gross Cloud Avoided (G)", "Cloud input tokens avoided by keeping files local", b1.G, {
        cls: "val-pos",
        text: "+" + fmtUsd(b1.G),
      }) +
      wfRow("Protocol & Local Overhead (−O)", "Spec tokens + returned result tokens + local/escalation cost", -(b1.O || 0), {
        cls: (b1.O || 0) > 0 ? "val-neg" : "val-muted",
        text: "-" + fmtUsd(b1.O),
      }) +
      wfRow("Net Token Savings (N = s·G − O)", "Token-only P&L (h = 0, failures count as pure cost)", b1.N, { total: true }) +
      wfRow("Engineer Time Value (Θ, h = 1)", `Counterfactual cloud wait minus ${(t.blocked_seconds || 0).toFixed(1)}s local blocked`, b1.theta_h1) +
      wfRow("Fully Loaded Net (N + Θ, h = 1)", "Total economic value including engineer wait time", b1.N_total_h1, { total: true });

    b2El.innerHTML =
      wfRow("Cheap Worker Gross (G₂)", "What a small cloud worker would have cost on input + output", b2.G, {
        cls: "val-pos",
        text: "+" + fmtUsd(b2.G),
      }) +
      wfRow("Local & Failure Overhead (−O₂)", "Local energy/hardware + wasted spec/result on failed calls", -(b2.O || 0), {
        cls: (b2.O || 0) > 0 ? "val-neg" : "val-muted",
        text: "-" + fmtUsd(b2.O),
      }) +
      wfRow("Net vs Cheap Worker (N₂, h = 0)", "Token-only comparison against subagent worker tier", b2.N, { total: true }) +
      wfRow("Verified Success Rate (s)", `95% Wilson lower bound: ${t.success_lb95 !== null ? fmtPct(t.success_lb95) : "—"}`, null, {
        cls: "val-muted",
        text: `${t.successes || 0}/${t.calls || 0} (${fmtPct(t.success_rate)})`,
      }) +
      wfRow("Context Bloat Calls", "Calls where returned bytes exceeded local bytes read", null, {
        cls: (t.bloat_calls || 0) > 0 ? "val-warn" : "val-pos",
        text: fmtInt(t.bloat_calls || 0),
      });

    // Group table
    const colNames = { task_class: "Task Class", model: "Model", session: "Session", day: "Day (UTC)" };
    document.getElementById("ledger-group-col").textContent = colNames[state.ledgerBy] || "Group";
    const groups = ledger.groups || [];
    if (!groups.length) {
      tbody.innerHTML = '<tr><td colspan="13" class="muted">No delegated calls in this ledger window.</td></tr>';
    } else {
      const verdictPill = (g) => {
        if ((g.B1?.N_total_h1 || 0) > 0 && (g.B1?.N || 0) > 0) return '<span class="badge badge-green">Positive</span>';
        if ((g.B1?.N || 0) > 0) return '<span class="badge badge-amber">Token+ / Slow</span>';
        return '<span class="badge badge-rose">Losing</span>';
      };
      tbody.innerHTML = groups
        .map(
          (g) => `
          <tr>
            <td><span class="mono">${esc(g.key)}</span></td>
            <td class="num">${fmtInt(g.calls)}</td>
            <td class="num">${fmtPct(g.success_rate)} <span class="muted">(${fmtPct(g.success_lb95)})</span></td>
            <td class="num">${fmtPct(g.strict_success_rate)}</td>
            <td class="num">${fmtInt(g.bloat_calls)}</td>
            <td class="num">${Number(g.blocked_seconds || 0).toFixed(1)}s</td>
            <td class="num mono">${fmtUsd(g.B1?.G)}</td>
            <td class="num mono">${fmtUsd(g.B1?.O)}</td>
            <td class="num mono ${usdClass(g.B1?.N)}">${fmtSignedUsd(g.B1?.N)}</td>
            <td class="num mono ${usdClass(g.B1?.theta_h1)}">${fmtSignedUsd(g.B1?.theta_h1)}</td>
            <td class="num mono ${usdClass(g.B1?.N_total_h1)}">${fmtSignedUsd(g.B1?.N_total_h1)}</td>
            <td class="num mono ${usdClass(g.B2?.N)}">${fmtSignedUsd(g.B2?.N)}</td>
            <td>${verdictPill(g)}</td>
          </tr>
        `
        )
        .join("");
    }

    // Provenance & Coverage
    const cov = ledger.coverage || {};
    document.getElementById("ledger-coverage-badge").textContent =
      `${fmtInt(cov.linked_to_client_session || 0)}/${fmtInt(cov.calls || 0)} linked`;

    const provMap = cov.provenance || {};
    const provKeys = Object.keys(provMap);
    if (!provKeys.length) {
      provEl.innerHTML = '<p class="muted">No provenance recorded in this window yet.</p>';
    } else {
      provEl.innerHTML = provKeys
        .map((term) => {
          const counts = provMap[term] || {};
          const chips = Object.entries(counts)
            .map(([lbl, cnt]) => `<span class="prov-chip prov-${esc(lbl)}">${esc(lbl)}: ${fmtInt(cnt)}</span>`)
            .join("");
          return `<div class="prov-card"><div class="prov-term">${esc(term)}</div><div class="prov-chips">${chips}</div></div>`;
        })
        .join("");
    }

    const a = ledger.assumptions || {};
    const items = [
      ["Native-read hook", cov.native_read_hook_seen ? "Observed (displaced reads deducted)" : "Not seen (R unverified)"],
      ["Client session linkage", `${fmtInt(cov.linked_to_client_session || 0)} of ${fmtInt(cov.calls || 0)} calls linked`],
      ["Preflight ctx refusals", `${fmtInt(cov.preflight_refusals || 0)} (excluded from failure rate)`],
      ["Cloud bytes / token", String(a.cloud_bytes_per_token ?? "—")],
      ["Engineer rate", a.engineer_cost_per_second ? `$${(a.engineer_cost_per_second * 3600).toFixed(0)}/hr` : "—"],
      ["Counterfactual W_cf", `${a.W_cf_read_seconds ?? "—"}s + A/${a.W_cf_cloud_output_tps ?? 60} tok/s (${a.W_cf_source || ""})`],
      ["Energy & Hardware mode", `energy: ${a.energy || "unset"} · hw: ${a.hardware_cost_mode || "marginal"}`],
      ["Holdout rate", `${((ledger.holdout_rate || 0) * 100).toFixed(0)}%`],
    ];
    assumpEl.innerHTML = items
      .map(
        ([k, v]) => `
        <div class="diag-item">
          <div class="diag-row">
            <span class="diag-name">${esc(k)}</span>
            <span class="mono muted" style="font-size:12px">${esc(v)}</span>
          </div>
        </div>
      `
      )
      .join("");
  }

  // --- View 3: Holdout & Outcomes ---
  function renderOutcomesView() {
    const out = state.outcomes;
    const banner = document.getElementById("outcomes-status-banner");
    const pill = document.getElementById("outcomes-pill");
    const head = document.getElementById("outcomes-headline");
    const sub = document.getElementById("outcomes-sub");
    const armsBody = document.querySelector("#outcomes-arms-table tbody");
    const sessBody = document.querySelector("#outcomes-sessions-table tbody");
    const sizingBadge = document.getElementById("outcomes-sizing-badge");
    const sessBadge = document.getElementById("outcomes-sessions-badge");
    if (!armsBody || !sessBody) return;

    if (!out) {
      armsBody.innerHTML = '<tr><td colspan="10" class="muted">Outcomes data unavailable.</td></tr>';
      sessBody.innerHTML = '<tr><td colspan="9" class="muted">No client sessions recorded.</td></tr>';
      return;
    }

    const comp = out.comparison || {};
    const arms = out.arms || {};
    const t = arms.treatment || {};
    const h = arms.holdout || {};
    const minArm = out.min_sessions_per_arm || 20;

    banner.classList.remove("positive", "warn", "negative");
    pill.classList.remove("positive", "warn", "negative", "neutral");

    if (comp.status === "ok" && comp.treatment_over_holdout !== undefined) {
      const ratio = Number(comp.treatment_over_holdout);
      const pct = ((1 - ratio) * 100).toFixed(1);
      const good = ratio < 1;
      banner.classList.add(good ? "positive" : "negative");
      pill.classList.add(good ? "positive" : "negative");
      pill.textContent = comp.significant ? (good ? "SIGNIFICANT WIN" : "SIGNIFICANT LOSS") : "INCONCLUSIVE";
      head.textContent = `Treatment ÷ Holdout FCPSO = ${ratio.toFixed(3)}x (${good ? "-" : "+"}${Math.abs(Number(pct)).toFixed(1)}%)`;
      sub.textContent = `95% Welch CI: [${comp.ci95[0].toFixed(3)}, ${comp.ci95[1].toFixed(3)}] · Treatment ${t.sessions || 0} sessions vs Holdout ${h.sessions || 0} sessions`;
    } else if (comp.status === "holdout_disabled") {
      pill.classList.add("neutral");
      pill.textContent = "HOLDOUT OFF";
      head.textContent = "Randomized holdout is disabled (holdout_rate = 0%).";
      sub.textContent = "Set `holdout_rate = 0.15` in ~/.config/subcortex/config.toml to run an A/B cost-per-outcome comparison.";
    } else {
      banner.classList.add("warn");
      pill.classList.add("warn");
      pill.textContent = "COLLECTING DATA";
      head.textContent = `Need ≥ ${minArm} sessions per arm with client OpenTelemetry (currently ${t.sessions || 0} treatment · ${h.sessions || 0} holdout).`;
      sub.textContent =
        comp.treatment_over_holdout !== undefined
          ? `Preliminary ratio ${comp.treatment_over_holdout.toFixed(3)}x (CI ${comp.ci95[0].toFixed(3)}–${comp.ci95[1].toFixed(3)}). Holdout rate: ${((out.holdout_rate || 0) * 100).toFixed(0)}%.`
          : `Holdout rate is ${((out.holdout_rate || 0) * 100).toFixed(0)}%. Enable client OTel export to populate measured session cloud spend & outcomes.`;
    }

    const sizing = out.sizing || {};
    sizingBadge.textContent = sizing.sessions_per_arm_for_20pct
      ? `20% power: ~${sizing.sessions_per_arm_for_20pct}/arm (sd=${sizing.sd_log_FCPSO})`
      : `Min ${minArm} sessions/arm`;

    const armRows = [
      ["treatment", "Treatment (Delegation On)", t, "badge-green"],
      ["holdout", "Holdout (Cloud Only)", h, "badge-amber"],
    ];
    armsBody.innerHTML = armRows
      .map(
        ([_k, label, a, cls]) => `
        <tr>
          <td><span class="badge ${cls}">${esc(label)}</span></td>
          <td class="num">${fmtInt(a.sessions || 0)}</td>
          <td class="num">${fmtInt(a.outcomes_K || 0)}</td>
          <td class="num mono">${fmtUsd(a.cost_usd || 0)}</td>
          <td class="num mono">${a.CPSO_usd != null ? fmtUsd(a.CPSO_usd) : "—"}</td>
          <td class="num mono">${a.FCPSO_h1_usd != null ? fmtUsd(a.FCPSO_h1_usd) : "—"}</td>
          <td class="num mono">${a.FCPSO_h0_usd != null ? fmtUsd(a.FCPSO_h0_usd) : "—"}</td>
          <td class="num">${a.busy_seconds_per_outcome != null ? `${a.busy_seconds_per_outcome}s` : "—"}</td>
          <td class="num">${a.compactions_per_session != null ? a.compactions_per_session : "—"}</td>
          <td class="num">${a.rate_limit_errors_per_session != null ? a.rate_limit_errors_per_session : "—"}</td>
        </tr>
      `
      )
      .join("");

    const sessions = out.sessions || [];
    sessBadge.textContent = `${fmtInt(sessions.length)} sessions`;
    if (!sessions.length) {
      sessBody.innerHTML =
        '<tr><td colspan="9" class="muted">No client-instrumented sessions yet (Claude Code / client OTel sessions appear here automatically).</td></tr>';
    } else {
      sessBody.innerHTML = sessions
        .slice(0, 50)
        .map((s) => {
          const armBadge =
            s.arm === "holdout"
              ? '<span class="badge badge-amber">holdout</span>'
              : '<span class="badge badge-green">treatment</span>';
          return `
            <tr class="clickable-row" data-out-session="${esc(s.session)}">
              <td><span class="mono">${esc(s.session.slice(0, 14))}</span></td>
              <td>${armBadge}</td>
              <td class="mono">${esc(fmtTimeShort(s.started_at))}</td>
              <td class="num">${fmtInt(s.outcomes_K)}</td>
              <td class="num">${fmtInt(s.delegations)} (${fmtInt(s.delegation_successes)} ok)</td>
              <td class="num mono">${fmtUsd(s.cost_usd)}</td>
              <td class="num mono ${usdClass(s.ledger_N_B1_usd)}">${fmtSignedUsd(s.ledger_N_B1_usd)}</td>
              <td class="num mono">${fmtUsd(s.FCPSO_h1_usd)}</td>
              <td class="num">${fmtInt(s.compactions)}</td>
            </tr>
          `;
        })
        .join("");

      sessBody.querySelectorAll("tr[data-out-session]").forEach((tr) => {
        tr.addEventListener("click", () => {
          state.sessionId = tr.getAttribute("data-out-session") || "";
          state.pageOffset = 0;
          switchMainView("activity");
          fetchAll();
        });
      });
    }
  }

  // --- Model Table ---
  function renderModelTable(data) {
    const tbody = document.querySelector("#model-table tbody");
    const rows = data.by_model || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted">No model telemetry yet.</td></tr>';
      return;
    }

    tbody.innerHTML = rows
      .map((r) => {
        const costs = calcNetCostForAggregate(
          r.prompt_tokens,
          r.completion_tokens,
          r.gross_cost_avoided_usd,
          r.net_cost_avoided_usd
        );
        const tps = r.avg_tokens_per_sec !== null ? r.avg_tokens_per_sec.toFixed(1) : "—";
        return `
          <tr class="clickable-row" data-model="${esc(r.model)}">
            <td>
              <span class="mono">${esc(r.model)}</span>
              ${
                r.cold_starts > 0
                  ? `<span class="cell-sub">${fmtInt(r.cold_starts)} cold start(s)</span>`
                  : ""
              }
            </td>
            <td class="num">${fmtInt(r.calls)}</td>
            <td class="num">${tps}</td>
            <td class="num">${fmtMs(r.warm_avg_ttft_ms)} / ${fmtMs(r.cold_avg_ttft_ms)}</td>
            <td class="num">${fmtMs(r.p50_latency_ms)} / ${fmtMs(r.p95_latency_ms)}</td>
            <td class="num">${fmtPct(r.first_pass_yield)}</td>
            <td class="num">${fmtUsd(costs.net)}</td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("tr[data-model]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const m = tr.getAttribute("data-model") || "";
        state.model = state.model === m ? "" : m;
        state.pageOffset = 0;
        fetchAll();
      });
    });
  }

  // --- Diagnostics (Rework, Errors, MCP Tool Events) ---
  function renderDiagnostics(data) {
    const rwEl = document.getElementById("rework-list");
    const rwList = data.by_rework_reason || [];
    if (!rwList.length) {
      rwEl.innerHTML = '<p class="muted">No rework events detected in this window.</p>';
    } else {
      const maxC = Math.max(1, ...rwList.map((x) => x.calls));
      rwEl.innerHTML = rwList
        .map(
          (x) => `
          <div class="diag-item">
            <div class="diag-row">
              <span class="diag-name">${esc(x.reason)}</span>
              <span class="badge badge-amber">${fmtInt(x.calls)} calls</span>
            </div>
            <div class="diag-bar-bg"><div class="diag-bar-fill" style="width:${(
              (x.calls / maxC) *
              100
            ).toFixed(1)}%;background:var(--amber)"></div></div>
            <div class="diag-row muted" style="font-size:11px">
              <span>Wasted: ${fmtMs(x.wasted_latency_ms)}</span>
              <span>Gross est: ${fmtUsd(x.gross_cost_usd)}</span>
            </div>
          </div>
        `
        )
        .join("");
    }

    const errEl = document.getElementById("error-list");
    const errList = data.by_error_type || [];
    if (!errList.length) {
      errEl.innerHTML = '<p class="muted">Zero errors or timeouts in this window.</p>';
    } else {
      const maxC = Math.max(1, ...errList.map((x) => x.calls));
      errEl.innerHTML = errList
        .map(
          (x) => `
          <div class="diag-item">
            <div class="diag-row">
              <span class="diag-name">${esc(x.error_type)}</span>
              <span class="badge badge-rose">${fmtInt(x.calls)}</span>
            </div>
            <div class="diag-bar-bg"><div class="diag-bar-fill" style="width:${(
              (x.calls / maxC) *
              100
            ).toFixed(1)}%;background:var(--rose)"></div></div>
            <div class="diag-row muted" style="font-size:11px">
              <span>Time lost: ${fmtMs(x.wasted_latency_ms)}</span>
            </div>
          </div>
        `
        )
        .join("");
    }

    const teEl = document.getElementById("tool-events-list");
    const teList = data.tool_invocations || [];
    if (!teList.length) {
      teEl.innerHTML =
        '<p class="muted">No MCP tool events recorded yet (new tool calls log here automatically).</p>';
    } else {
      const maxC = Math.max(1, ...teList.map((x) => x.calls));
      teEl.innerHTML = teList
        .map(
          (x) => `
          <div class="diag-item">
            <div class="diag-row">
              <span class="diag-name">${esc(x.tool_name)}</span>
              <span class="badge badge-blue">${fmtInt(x.calls)} calls</span>
            </div>
            <div class="diag-bar-bg"><div class="diag-bar-fill" style="width:${(
              (x.calls / maxC) *
              100
            ).toFixed(1)}%;background:var(--blue)"></div></div>
            <div class="diag-row muted" style="font-size:11px">
              <span>OK: ${fmtInt(x.ok_calls)} · Err: ${fmtInt(x.error_calls)}</span>
              <span>Avg: ${fmtMs(x.avg_latency_ms)}</span>
            </div>
          </div>
        `
        )
        .join("");
    }

    const skipsEl = document.getElementById("skips-list");
    if (skipsEl) {
      const skipReasons = data.skips?.by_reason || [];
      if (!skipReasons.length) {
        skipsEl.innerHTML = '<p class="muted" style="font-size:12px">No skipped delegations recorded in this window.</p>';
      } else {
        const maxS = Math.max(1, ...skipReasons.map((x) => x.count));
        skipsEl.innerHTML =
          `<div class="muted" style="font-size:11px;font-weight:600;margin-bottom:4px">Skipped Delegations (${fmtInt(
            data.skips?.total_skips || 0
          )})</div>` +
          skipReasons
            .map(
              (x) => `
              <div class="diag-item">
                <div class="diag-row">
                  <span class="diag-name">${esc(x.reason_code)}</span>
                  <span class="badge badge-indigo">${fmtInt(x.count)}</span>
                </div>
                <div class="diag-bar-bg"><div class="diag-bar-fill" style="width:${(
                  (x.count / maxS) *
                  100
                ).toFixed(1)}%;background:var(--indigo)"></div></div>
              </div>
            `
            )
            .join("");
      }
    }
  }

  // --- Invocation Log Table ---
  function renderCallsTable() {
    const page = state.callsPage || { total: 0, limit: state.pageLimit, offset: 0, items: [] };
    const tbody = document.querySelector("#calls-table tbody");
    document.getElementById("calls-count-badge").textContent = fmtInt(page.total);

    if (!page.items.length) {
      tbody.innerHTML =
        '<tr><td colspan="10" class="muted">No invocations match the current filters.</td></tr>';
    } else {
      tbody.innerHTML = page.items
        .map((c) => {
          const flags = [];
          if (c.status === "ok") flags.push('<span class="badge badge-green">OK</span>');
          else if (c.status === "timeout") flags.push('<span class="badge badge-rose">TIMEOUT</span>');
          else flags.push('<span class="badge badge-rose">ERROR</span>');

          if (c.is_rework) flags.push('<span class="badge badge-amber">Rework</span>');
          if (c.context_bloat) flags.push('<span class="badge badge-rose">Bloat</span>');
          if (c.degenerate_output) flags.push('<span class="badge badge-rose">Degenerate</span>');
          if (c.cache_ttl_risk) flags.push('<span class="badge badge-amber">TTL Risk</span>');
          if (c.cold_start) flags.push('<span class="badge badge-indigo">Cold</span>');

          const netCost =
            c.status === "ok"
              ? (state.whatIfModel
                  ? calcCost(c.prompt_tokens, c.completion_tokens, c.net_cost_avoided_usd)
                  : c.net_cost_avoided_usd)
              : 0;

          const preview = c.instruction_preview
            ? esc(c.instruction_preview)
            : '<span class="muted">(no preview)</span>';
          const fileHint =
            c.files_count > 0
              ? `<span class="cell-sub">📄 ${c.files_count} file(s): ${esc(
                  (c.files || []).slice(0, 2).join(", ")
                )}${c.files_count > 2 ? "…" : ""}</span>`
              : "";
          const offloadStr =
            c.bytes_read_locally > 0
              ? `${fmtBytes(c.bytes_read_locally)}${
                  c.context_compression_ratio ? ` (${c.context_compression_ratio}x)` : ""
                }`
              : "—";

          return `
            <tr data-call-id="${c.id}">
              <td class="mono" style="white-space:nowrap">${esc(fmtTimeShort(c.timestamp))}</td>
              <td class="mono">${esc(c.model)}</td>
              <td><span class="badge badge-muted">${esc(c.task_tag)}</span></td>
              <td class="cell-trunc" title="${esc(c.instruction_preview || "")}">${preview}${fileHint}</td>
              <td><div class="flags-group">${flags.join("")}</div></td>
              <td class="num">${fmtCompact(c.total_tokens)}</td>
              <td class="num">${offloadStr}</td>
              <td class="num">${fmtMs(c.ttft_ms)} / ${fmtMs(c.total_latency_ms)}</td>
              <td class="num">${c.tokens_per_sec !== null ? c.tokens_per_sec.toFixed(1) : "—"}</td>
              <td class="num">${fmtUsd(netCost)}</td>
            </tr>
          `;
        })
        .join("");

      tbody.querySelectorAll("tr[data-call-id]").forEach((tr) => {
        tr.addEventListener("click", () => {
          openCallDetail(Number(tr.getAttribute("data-call-id")));
        });
      });
    }

    const start = page.total === 0 ? 0 : page.offset + 1;
    const end = Math.min(page.total, page.offset + page.items.length);
    document.getElementById(
      "pagination-info"
    ).textContent = `Showing ${start}–${end} of ${fmtInt(page.total)} invocations`;
    document.getElementById("btn-prev-page").disabled = page.offset <= 0;
    document.getElementById("btn-next-page").disabled = page.offset + page.limit >= page.total;
  }

  // --- Skipped Delegations Table ---
  function renderSkipsTable(data) {
    const skips = data.skips?.recent || [];
    const totalSkips = data.skips?.total_skips || skips.length;
    const badge = document.getElementById("skips-count-badge");
    if (badge) badge.textContent = fmtInt(totalSkips);
    const tbody = document.querySelector("#skips-table tbody");
    if (!tbody) return;

    if (!skips.length) {
      tbody.innerHTML =
        '<tr><td colspan="6" class="muted">No skipped delegations recorded in this window.</td></tr>';
      return;
    }

    tbody.innerHTML = skips
      .map((sk) => {
        const reasonClass =
          sk.reason_code === "prior_low_quality" ? "badge-rose" : "badge-indigo";
        const files = sk.candidate_files || [];
        const filesStr = files.length
          ? `${esc(files.slice(0, 3).join(", "))}${files.length > 3 ? ` (+${files.length - 3} more)` : ""}`
          : '<span class="muted">—</span>';
        return `
          <tr>
            <td class="mono" style="white-space:nowrap">${esc(fmtTimeShort(sk.timestamp))}</td>
            <td class="mono" title="${esc(sk.session_id)}">${esc(sk.session_id.slice(0, 12))}…</td>
            <td><span class="badge ${reasonClass}">${esc(sk.reason_code)}</span></td>
            <td><span class="badge badge-muted">${esc(sk.task_tag || "(untagged)")}</span></td>
            <td class="mono" style="font-size:12px">${filesStr}</td>
            <td>${sk.note ? esc(sk.note) : '<span class="muted">—</span>'}</td>
          </tr>
        `;
      })
      .join("");
  }

  // --- Sessions Table ---
  function renderSessionsTable(data) {
    const sessions = data.sessions || [];
    document.getElementById("sessions-count-badge").textContent = fmtInt(sessions.length);
    const tbody = document.querySelector("#sessions-table tbody");

    if (!sessions.length) {
      tbody.innerHTML = '<tr><td colspan="10" class="muted">No sessions in this window.</td></tr>';
      return;
    }

    tbody.innerHTML = sessions
      .map((s) => {
        const tagsHtml = (s.tags || [])
          .slice(0, 3)
          .map((t) => `<span class="badge badge-muted">${esc(t)}</span>`)
          .join(" ");
        const skipReasonBadges = (s.skip_reasons || [])
          .map((r) => `<span class="badge ${r === "prior_low_quality" ? "badge-rose" : "badge-indigo"}">skip:${esc(r)}</span>`)
          .join(" ");
        const escBadge = s.session_escalated
          ? ` <span class="badge badge-rose" title="prior_low_quality skip escalated ${fmtInt(
              s.escalated_files_count
            )} file(s)">Escalated (${fmtInt(s.escalated_files_count)})</span>`
          : s.skip_only
          ? ` <span class="badge badge-indigo" title="Session skipped local delegation (${fmtInt(
              s.skip_count
            )} skip event)">Skip-only</span>`
          : "";
        return `
          <tr>
            <td class="mono" title="${esc(s.session_id)}">${esc(s.session_id.slice(0, 12))}…${escBadge}</td>
            <td class="mono">${esc(fmtTimeShort(s.last_call_at))}</td>
            <td class="num">${fmtMs(s.duration_seconds * 1000)}</td>
            <td class="num">${fmtInt(s.calls)} <span class="muted">(${
              s.skip_only ? `${fmtInt(s.skip_count)} skip` : `${fmtInt(s.ok_calls)} ok`
            })</span></td>
            <td class="num">${fmtInt(s.rework_calls)}</td>
            <td class="num">${fmtCompact(s.total_tokens)}</td>
            <td class="num">${fmtBytes(s.bytes_read_locally)}</td>
            <td class="num">${fmtUsd(s.net_cost_avoided_usd)}</td>
            <td><div class="flags-group">${tagsHtml}${skipReasonBadges}</div></td>
            <td class="num">
              <button class="btn btn-secondary compact btn-filter-session" data-sid="${esc(
                s.session_id
              )}" data-skip-only="${s.skip_only ? "1" : "0"}" type="button">Filter</button>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll(".btn-filter-session").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.sessionId = btn.getAttribute("data-sid") || "";
        state.pageOffset = 0;
        const isSkipOnly = btn.getAttribute("data-skip-only") === "1";
        switchExplorerTab(isSkipOnly ? "skips" : "calls");
        fetchAll();
      });
    });
  }

  // --- Live Capabilities Tab ---
  function renderCapabilities(caps) {
    const container = document.getElementById("capabilities-content");
    const b = caps.backend || {};
    const hw = caps.hardware || {};
    const models = caps.models || [];
    const gpus = hw.gpus || [];

    const gpuCards = gpus.length
      ? gpus
          .map((g) => {
            const pct =
              g.vram_total_mb && g.vram_used_mb
                ? Math.min(100, (g.vram_used_mb / g.vram_total_mb) * 100)
                : 0;
            return `
              <div class="cap-card">
                <h4>GPU [${esc(g.index)}]</h4>
                <div class="mono" style="font-weight:600">${esc(g.name)}</div>
                <div class="muted" style="font-size:12px;margin-top:4px">
                  VRAM: ${fmtInt(g.vram_free_mb)} MiB free / ${fmtInt(g.vram_total_mb)} MiB total
                </div>
                <div class="meter"><div style="width:${pct.toFixed(1)}%"></div></div>
              </div>
            `;
          })
          .join("")
      : `<div class="cap-card"><h4>GPU</h4><div class="muted">No local GPU detected or remote host (${esc(
          hw.host_scope || "unknown"
        )})</div></div>`;

    const modelRows = models.length
      ? models
          .map((m) => {
            const p = m.observed_performance || {};
            const badge =
              m.state === "warm"
                ? '<span class="badge badge-green">WARM</span>'
                : '<span class="badge badge-muted">COLD</span>';
            const effCtx = m.effective_context_length || m.context_window;
            const ctxLabel = effCtx
              ? `${fmtInt(effCtx)}${
                  m.trained_context_length && m.trained_context_length !== effCtx
                    ? ` <span class="muted">/ ${fmtInt(m.trained_context_length)}</span>`
                    : ""
                }${m.effective_context_source ? ` <span class="muted">(${esc(m.effective_context_source)})</span>` : ""}`
              : "—";
            const vramLabel = m.vram_mb
              ? `${m.vram_mb} MiB${m.gpu_offload_pct !== null && m.gpu_offload_pct !== undefined ? ` (${m.gpu_offload_pct}%)` : ""}`
              : "—";
            return `
              <tr>
                <td class="mono">${esc(m.name)}${
                  m.capability_tier && m.capability_tier !== "unknown"
                    ? ` <span class="badge badge-muted">${esc(m.capability_tier)}</span>`
                    : ""
                }</td>
                <td>${badge}</td>
                <td class="mono">${esc(m.parameter_size || "—")}</td>
                <td class="mono">${esc(m.quantization || "—")}</td>
                <td class="num">${ctxLabel}</td>
                <td class="num">${vramLabel}</td>
                <td class="num">${p.avg_tokens_per_sec ? p.avg_tokens_per_sec.toFixed(1) : "—"}</td>
                <td class="num">${fmtMs(p.avg_warm_ttft_ms)}</td>
                <td class="num">${p.success_rate !== undefined && p.success_rate !== null ? fmtPct(p.success_rate) : "—"}</td>
              </tr>
            `;
          })
          .join("")
      : '<tr><td colspan="9" class="muted">No models discovered from backend.</td></tr>';

    container.innerHTML = `
      <div class="cap-cards">
        <div class="cap-card">
          <h4>Inference Backend</h4>
          <div class="flags-group" style="margin-bottom:6px">
            <span class="badge ${b.reachable ? "badge-green" : "badge-rose"}">${
      b.reachable ? "REACHABLE" : "UNREACHABLE"
    }</span>
            <span class="badge badge-muted">${esc(b.type)}</span>
          </div>
          <div class="mono" style="font-size:12px">${esc(b.url)}</div>
          ${b.error ? `<div class="muted" style="color:var(--rose);font-size:12px;margin-top:4px">${esc(b.error)}</div>` : ""}
          <div class="muted" style="font-size:12px;margin-top:4px">Recommended: <code>${esc(
            b.recommended_model || "none"
          )}</code></div>
        </div>
        <div class="cap-card">
          <h4>Host System</h4>
          <div class="mono">${esc(hw.platform || "—")} (${esc(hw.cpu_count || "?")} CPUs)</div>
          <div class="muted" style="font-size:12px;margin-top:4px">
            RAM: ${fmtInt(hw.ram_available_mb)} MiB free / ${fmtInt(hw.ram_total_mb)} MiB total
          </div>
          <div class="muted" style="font-size:12px;margin-top:4px">
            Sandbox dirs: ${esc((caps.sandbox?.allowed_dirs || []).join(", "))}
          </div>
        </div>
        ${gpuCards}
      </div>

      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>State</th>
              <th>Params</th>
              <th>Quant</th>
              <th class="num">Context</th>
              <th class="num">VRAM</th>
              <th class="num">Rolling Tok/s</th>
              <th class="num">Warm TTFT</th>
              <th class="num">Success</th>
            </tr>
          </thead>
          <tbody>${modelRows}</tbody>
        </table>
      </div>
    `;
  }

  // --- Call Inspector Drawer ---
  function renderCallDetail(d) {
    document.getElementById("drawer-title").textContent = `Invocation #${d.id} · ${d.model}`;
    document.getElementById("drawer-subtitle").textContent = `${fmtTimeShort(
      d.timestamp
    )} UTC · session ${d.session_id}`;

    const totalLat = Math.max(1, d.total_latency_ms || 0);
    const loadMs = Math.min(totalLat, d.load_duration_ms || 0);
    const ttftNonLoad = Math.max(0, Math.min(totalLat - loadMs, (d.ttft_ms || 0) - loadMs));
    const genMs = Math.max(0, totalLat - loadMs - ttftNonLoad);

    const flags = [];
    flags.push(
      d.status === "ok"
        ? '<span class="badge badge-green">OK</span>'
        : `<span class="badge badge-rose">${esc(d.status.toUpperCase())}</span>`
    );
    if (d.is_rework) flags.push(`<span class="badge badge-amber">Rework: ${esc(d.rework_reason || "yes")}</span>`);
    if (d.context_bloat) flags.push('<span class="badge badge-rose">Context Bloat</span>');
    if (d.degenerate_output) flags.push(`<span class="badge badge-rose">Degenerate: ${esc(d.degenerate_reason || "yes")}</span>`);
    if (d.cache_ttl_risk) flags.push('<span class="badge badge-amber">Cache TTL Risk</span>');
    if (d.cold_start) flags.push('<span class="badge badge-indigo">Cold Start</span>');
    if (d.output_format) flags.push(`<span class="badge badge-blue">Format: ${esc(d.output_format)}</span>`);

    const filesHtml = (d.files || []).length
      ? `<div class="code-block">${(d.files || []).map((f) => esc(f)).join("\n")}</div>`
      : '<p class="muted">No pass-by-reference files attached.</p>';

    const errorHtml =
      d.error_message || d.error_type
        ? `<div class="detail-section">
             <h4>Error Details</h4>
             <div class="error-banner">${esc(d.error_type || "error")}: ${esc(
            d.error_message || ""
          )}</div>
           </div>`
        : "";

    const neighborsHtml = (d.session_neighbors || [])
      .map(
        (n) => `
        <div class="neighbor-item ${n.is_current ? "current" : ""}" data-nid="${n.id}">
          <div style="min-width:0">
            <div class="mono" style="font-size:12px">
              #${n.id} · ${esc(n.task_tag)} · ${esc(n.model)}
              ${n.is_rework ? '<span class="badge badge-amber">rework</span>' : ""}
              ${n.status !== "ok" ? `<span class="badge badge-rose">${esc(n.status)}</span>` : ""}
            </div>
            <div class="muted cell-trunc" style="font-size:11px;max-width:340px">${esc(
              n.instruction_preview || fmtTimeShort(n.timestamp)
            )}</div>
          </div>
          <div class="mono" style="font-size:11px;text-align:right;white-space:nowrap">
            ${fmtMs(n.total_latency_ms)}<br/>${fmtUsd(n.estimated_cost_usd)}
          </div>
        </div>
      `
      )
      .join("");

    const body = document.getElementById("drawer-body");
    body.innerHTML = `
      <div class="flags-group">${flags.join("")}</div>

      ${errorHtml}

      <div class="detail-section">
        <h4>Instruction Preview (${fmtInt(d.instruction_chars)} chars)</h4>
        <div class="code-block">${esc(d.instruction_preview || "(not recorded for older calls)")}</div>
      </div>

      <div class="detail-section">
        <h4>ROI &amp; Token Breakdown</h4>
        <div class="detail-kv">
          <div class="kv-box">
            <div class="kv-label">Net / Gross / Re-ingest Cost</div>
            <div class="kv-val">${fmtUsd(d.net_cost_avoided_usd)} / ${fmtUsd(d.estimated_cost_usd)} / -${fmtUsd(d.cloud_reingestion_cost_usd || 0)}</div>
          </div>
          <div class="kv-box">
            <div class="kv-label">Reference Cloud Model</div>
            <div class="kv-val">${esc(d.reference_model)}</div>
          </div>
          <div class="kv-box">
            <div class="kv-label">Prompt / Completion Tokens</div>
            <div class="kv-val">${fmtInt(d.prompt_tokens)} / ${fmtInt(d.completion_tokens)} ${
      d.tokens_estimated ? "(est)" : ""
    }</div>
          </div>
          <div class="kv-box">
            <div class="kv-label">Throughput</div>
            <div class="kv-val">${d.tokens_per_sec !== null ? d.tokens_per_sec.toFixed(2) + " tok/s" : "—"}</div>
          </div>
        </div>
      </div>

      <div class="detail-section">
        <h4>Latency Breakdown (${fmtMs(d.total_latency_ms)} total)</h4>
        <div class="latency-bar" title="Load / TTFT / Generation">
          <div class="lat-load" style="width:${((loadMs / totalLat) * 100).toFixed(1)}%"></div>
          <div class="lat-ttft" style="width:${((ttftNonLoad / totalLat) * 100).toFixed(1)}%"></div>
          <div class="lat-gen" style="width:${((genMs / totalLat) * 100).toFixed(1)}%"></div>
        </div>
        <div class="chart-legend" style="font-size:11px">
          <span class="legend-item"><span class="legend-swatch" style="background:var(--amber)"></span>Load: ${fmtMs(d.load_duration_ms)}</span>
          <span class="legend-item"><span class="legend-swatch" style="background:var(--blue)"></span>TTFT: ${fmtMs(d.ttft_ms)}</span>
          <span class="legend-item"><span class="legend-swatch" style="background:var(--green)"></span>Gen: ${fmtMs(genMs)}</span>
        </div>
      </div>

      <div class="detail-section">
        <h4>Pass-by-Reference Context Offload (${fmtInt(d.files_count)} files)</h4>
        <div class="detail-kv" style="margin-bottom:8px">
          <div class="kv-box">
            <div class="kv-label">Read Locally → Returned</div>
            <div class="kv-val">${fmtBytes(d.bytes_read_locally)} → ${fmtBytes(d.bytes_returned_to_cloud)}</div>
          </div>
          <div class="kv-box">
            <div class="kv-label">Compression Ratio</div>
            <div class="kv-val">${d.context_compression_ratio ? d.context_compression_ratio + "x" : "—"}</div>
          </div>
        </div>
        ${filesHtml}
      </div>

      <div class="detail-section">
        <h4>Session Timeline (${(d.session_neighbors || []).length} calls in session)</h4>
        <div class="diag-list">${neighborsHtml}</div>
      </div>
    `;

    body.querySelectorAll(".neighbor-item[data-nid]").forEach((el) => {
      el.addEventListener("click", () => {
        const nid = Number(el.getAttribute("data-nid"));
        if (nid && nid !== d.id) openCallDetail(nid);
      });
    });
  }

  // --- Tabs & Controls Wiring ---
  function switchMainView(viewName) {
    state.view = viewName;
    document.querySelectorAll("#main-nav-tabs .nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-view") === viewName);
    });
    for (const v of ["overview", "ledger", "outcomes", "activity"]) {
      const el = document.getElementById(`view-${v}`);
      if (el) el.classList.toggle("hidden", v !== viewName);
    }
    if (viewName === "activity" && state.explorerTab === "capabilities" && !state.capabilitiesLoaded) {
      fetchCapabilities();
    }
  }

  function switchExplorerTab(tabName) {
    state.explorerTab = tabName;
    document.querySelectorAll("#explorer-tabs .tab-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-tab") === tabName);
    });
    document.getElementById("tab-calls").classList.toggle("hidden", tabName !== "calls");
    const skipsTab = document.getElementById("tab-skips");
    if (skipsTab) skipsTab.classList.toggle("hidden", tabName !== "skips");
    document.getElementById("tab-sessions").classList.toggle("hidden", tabName !== "sessions");
    document
      .getElementById("tab-capabilities")
      .classList.toggle("hidden", tabName !== "capabilities");
    document.getElementById("calls-search-wrap").classList.toggle("hidden", tabName !== "calls");
    if (tabName === "capabilities") {
      fetchCapabilities();
    }
  }

  function scheduleAutoRefresh() {
    if (state.refreshTimer) {
      clearInterval(state.refreshTimer);
      state.refreshTimer = null;
    }
    if (state.autoRefreshMs > 0) {
      state.refreshTimer = setInterval(fetchAll, state.autoRefreshMs);
    }
  }

  function initTheme() {
    const saved = localStorage.getItem("subcortex-theme");
    if (saved === "light" || saved === "dark") {
      document.documentElement.setAttribute("data-theme", saved);
    }
    const updateIcon = () => {
      const t = document.documentElement.getAttribute("data-theme");
      document.getElementById("btn-theme").textContent = t === "light" ? "☾" : "☀";
    };
    updateIcon();
    document.getElementById("btn-theme").addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "light" ? "dark" : "light";
      document.documentElement.setAttribute("data-theme", next);
      localStorage.setItem("subcortex-theme", next);
      updateIcon();
    });
  }

  function initEvents() {
    // Primary view nav tabs
    document.querySelectorAll("#main-nav-tabs .nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        switchMainView(btn.getAttribute("data-view") || "overview");
      });
    });
    document.querySelectorAll("[data-jump-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        switchMainView(btn.getAttribute("data-jump-view") || "overview");
      });
    });

    // Ledger group-by tabs
    document.querySelectorAll("#ledger-group-tabs .tab-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#ledger-group-tabs .tab-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.ledgerBy = btn.getAttribute("data-by") || "task_class";
        fetchLedgerOnly();
      });
    });

    // Outcome metric switcher
    document.querySelectorAll("#outcome-metric-tabs .tab-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#outcome-metric-tabs .tab-pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.outcomeMetric = btn.getAttribute("data-outcome") || "commits";
        fetchOutcomesOnly();
      });
    });

    // Period pills
    document.querySelectorAll(".period-pills .pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".period-pills .pill").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.period = btn.getAttribute("data-period") || "7d";
        state.pageOffset = 0;
        fetchAll();
      });
    });

    // Filters
    document.getElementById("filter-model").addEventListener("change", (e) => {
      state.model = e.target.value;
      state.pageOffset = 0;
      fetchAll();
    });
    document.getElementById("filter-tag").addEventListener("change", (e) => {
      state.taskTag = e.target.value;
      state.pageOffset = 0;
      fetchAll();
    });
    document.getElementById("filter-session").addEventListener("change", (e) => {
      state.sessionId = e.target.value;
      state.pageOffset = 0;
      fetchAll();
    });
    document.getElementById("filter-status").addEventListener("change", (e) => {
      state.status = e.target.value;
      state.pageOffset = 0;
      fetchAll();
    });
    document.getElementById("filter-rework").addEventListener("change", (e) => {
      state.reworkOnly = e.target.checked;
      state.pageOffset = 0;
      fetchAll();
    });
    document.getElementById("btn-clear-filters").addEventListener("click", () => {
      state.model = "";
      state.taskTag = "";
      state.sessionId = "";
      state.status = "";
      state.reworkOnly = false;
      state.search = "";
      state.whatIfModel = "";
      state.pageOffset = 0;
      document.getElementById("filter-status").value = "";
      document.getElementById("filter-rework").checked = false;
      document.getElementById("calls-search").value = "";
      fetchAll();
    });

    // What-if pricing comparator
    document.getElementById("whatif-model").addEventListener("change", (e) => {
      state.whatIfModel = e.target.value;
      renderAll();
    });

    // Time-series metric switcher
    document.querySelectorAll("#ts-metric-tabs .tab-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        document
          .querySelectorAll("#ts-metric-tabs .tab-pill")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.tsMetric = btn.getAttribute("data-metric") || "calls";
        if (state.analytics) renderTimeseriesChart(state.analytics);
      });
    });

    // Explorer tabs
    document.querySelectorAll("#explorer-tabs .tab-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        switchExplorerTab(btn.getAttribute("data-tab") || "calls");
      });
    });

    // Search debounce
    let searchDebounce = null;
    document.getElementById("calls-search").addEventListener("input", (e) => {
      clearTimeout(searchDebounce);
      searchDebounce = setTimeout(() => {
        state.search = e.target.value.trim();
        state.pageOffset = 0;
        fetchCallsOnly();
      }, 220);
    });

    // Pagination
    document.getElementById("btn-prev-page").addEventListener("click", () => {
      state.pageOffset = Math.max(0, state.pageOffset - state.pageLimit);
      fetchCallsOnly();
    });
    document.getElementById("btn-next-page").addEventListener("click", () => {
      state.pageOffset += state.pageLimit;
      fetchCallsOnly();
    });

    // Refresh & Exports
    document.getElementById("btn-refresh").addEventListener("click", () => {
      fetchAll();
      if (state.explorerTab === "capabilities") fetchCapabilities();
    });
    document.getElementById("auto-refresh-select").addEventListener("change", (e) => {
      state.autoRefreshMs = Number(e.target.value || 0);
      scheduleAutoRefresh();
    });
    document.getElementById("btn-export-csv").addEventListener("click", () => {
      window.location.href = "/api/export.csv?" + buildFilterParams(true);
    });
    document.getElementById("btn-export-json").addEventListener("click", () => {
      window.location.href = "/api/export.json?" + buildFilterParams(true);
    });

    // Drawer close
    document.getElementById("drawer-close").addEventListener("click", closeDrawer);
    document.getElementById("drawer-backdrop").addEventListener("click", closeDrawer);
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeDrawer();
    });
  }

  initTheme();
  initEvents();
  fetchAll();
  scheduleAutoRefresh();
})();
