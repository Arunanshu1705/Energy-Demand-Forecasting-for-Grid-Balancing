/* GridPulse AI — page modules (vanilla JS SPA) */
(function () {
  const C = window.GPCharts;
  const state = { forecastPrefill: null };

  function kpi(label, value, sub, cls) {
    return `<div class="card kpi"><div class="label">${esc(label)}</div><div class="value ${cls || ""}">${value}</div><div class="sub">${sub || ""}</div></div>`;
  }
  function pill(status) {
    const map = { available: "ok", ok: "ok", succeeded: "ok", running: "info", queued: "warn", failed: "err", unavailable: "warn", missing: "err", completed: "ok" };
    return `<span class="pill ${map[status] || ""}">${esc(status)}</span>`;
  }
  function table(headers, rows) {
    if (!rows || !rows.length) return emptyBox("No records");
    return `<div class="table-wrap"><table><thead><tr>${headers.map((h) => `<th>${esc(h.label || h)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${headers.map((h) => {
      const key = h.key || h;
      const v = typeof h === "object" ? r[h.key] : r[h];
      const cls = h.num ? "num" : "";
      const html = h.html ? h.html(v, r) : esc(v);
      return `<td class="${cls}">${html}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table></div>`;
  }
  function jobStatusHtml(job) {
    if (!job) return "—";
    return `${pill(job.status)} <span class="muted small">${esc(shortTs(job.finished_at || job.started_at || job.created_at))}</span>`;
  }

  /* ---------------- Overview ---------------- */
  async function overview(el) {
    el.innerHTML = `<div class="grid kpi" id="ov-kpis"></div>
      <div class="section-title">Grid demand</div>
      <div class="grid two">
        <div class="card"><h3>Daily energy demand (kWh)</h3><div id="ov-daily"></div></div>
        <div class="card"><h3>Average hourly profile (kWh per 15-min interval)</h3><div id="ov-hourly"></div></div>
      </div>
      <div class="section-title">Recent forecast jobs</div>
      <div class="card"><div id="ov-jobs"></div></div>
      <div class="section-title">System status</div>
      <div class="grid three" id="ov-status"></div>`;

    const safe = (p) => p.catch(() => null);
    const [summary, status, daily, hourly, fcSum, models, comp, jobsRes] = await Promise.all([
      safe(get("/data/summary")), safe(get("/system/status")),
      safe(get("/data/trend?view=daily")), safe(get("/data/trend?view=hourly")),
      safe(get("/forecast/summary")), safe(get("/models")),
      safe(get("/models/comparison")), safe(get("/forecast/jobs?limit=8")),
    ]);

    if (!summary) {
      document.getElementById("ov-kpis").innerHTML = "";
      document.getElementById("ov-status").innerHTML = errorBox(null, new Error("Dataset summary unavailable — check /api/v1/data/summary"));
    } else {
      const splits = summary.splits || {};
      const splitList = Object.values(splits).filter((s) => s && typeof s === "object");
      const latestTs = splitList.map((s) => s.max_ts).filter(Boolean).sort().pop();
      const baseModels = (models?.models || []).filter((m) => m.kind === "baseline");
      const mlAvail = (models?.models || []).filter((m) => m.status === "available" && m.kind !== "baseline");
      const allRows = [...(comp?.baselines || []), ...(comp?.phase5_val_sep_models || [])];
      const wapes = allRows.map((r) => r.wape).filter((v) => typeof v === "number" && isFinite(v));
      const bestWape = wapes.length ? Math.min(...wapes) : null;
      const totalJobs = fcSum?.total_jobs ?? 0;
      const succJobs = fcSum?.succeeded ?? 0;
      const failJobs = fcSum?.failed ?? 0;
      const successRate = totalJobs ? Math.round((succJobs / totalJobs) * 100) : null;

      document.getElementById("ov-kpis").innerHTML = [
        kpi("Feeders (master)", fmtInt(summary.master?.distinct_meters), `${fmtInt(summary.master?.rows)} master rows`),
        kpi("Substations", fmtInt(summary.master?.substations), `${fmtInt(summary.master?.divisions)} divisions · ${fmtInt(summary.master?.circles)} circles`),
        kpi("Historical records", fmtInt(summary.totals?.total_historical_rows), `train ${fmtInt(summary.totals?.train_rows)} + val ${fmtInt(summary.totals?.val_rows)}`),
        kpi("Latest data", shortTs(latestTs), "max INTERVAL_END_TIME"),
        kpi("Forecast horizon", "Month-ahead", "Protocol B fixed-origin (Oct 2026 task)"),
        kpi("Inference engine", status?.forecasting_engine?.status === "available" ? "Baselines ready" : "Limited", `${(status?.models_available || []).length} model(s) available · ${(status?.models_unavailable || []).length} awaiting Phase 5 artifacts`),
        kpi("Forecast jobs", fmtInt(totalJobs), `${fmtInt(succJobs)} succeeded · ${fmtInt(failJobs)} failed`),
        kpi("Job success rate", successRate === null ? "—" : successRate + "%", successRate === null ? "no jobs yet" : "of submitted forecast jobs"),
        kpi("Best validation WAPE", bestWape === null ? "—" : fmtPct(bestWape), bestWape === null ? "run Phase 2/4/5 for verified metrics" : "lowest verified WAPE across stored results"),
        kpi("Test keys (Oct)", fmtInt(summary.totals?.test_key_rows), summary.test_keys_match_expected ? "matches expected 3,771,493" : "count mismatch!"),
      ].join("");
    }

    const dRows = ((daily?.rows) || []).map((r) => [String(r.bucket ?? "").slice(0, 10), r.kwh]).filter((p) => p[0]);
    C.lineChart(document.getElementById("ov-daily"), {
      series: [{ name: "Daily kWh", points: dRows, fill: true }],
      height: 240, yFmt: (v) => fmt(v, 0),
    });
    C.barChart(document.getElementById("ov-hourly"), {
      labels: ((hourly?.rows) || []).map((r) => r.bucket),
      values: ((hourly?.rows) || []).map((r) => r.mean_kwh),
      height: 240, fmt: (v) => fmt(v, 2),
    });

    const jobRows = (jobsRes?.jobs || []).slice(0, 8);
    document.getElementById("ov-jobs").innerHTML = jobRows.length ? table([
      { key: "id", label: "Job", html: (v) => `<span class="mono">${esc(v)}</span>` },
      { key: "params", label: "Model", html: (v) => esc(v?.model || "") },
      { key: "params", label: "Protocol", html: (v) => esc(v?.protocol || "") },
      { key: "created_at", label: "Created", html: (v) => shortTs(v) },
      { key: "status", label: "Status", html: (v, r) => jobStatusHtml(r) },
      { key: "error", label: "Error", html: (v) => v ? `<span class="small" style="color:var(--red)">${esc(String(v).slice(0, 90))}</span>` : "—" },
    ], jobRows) + `<div style="margin-top:8px"><a href="#/forecast" class="btn sm">Open Forecasting Centre →</a></div>`
      : emptyBox("No forecast jobs yet — generate one in the Forecasting Centre.");

    if (status) {
      document.getElementById("ov-status").innerHTML = `
        <div class="card"><h3>API</h3><div>${pill("ok")} <span class="muted small">${esc(status.service)} v${esc(status.version || status.api_version || "")}</span></div></div>
        <div class="card"><h3>Datasets</h3><div>${pill(status.datasets_ready ? "ok" : "err")} <span class="muted small">${status.datasets_ready ? "All splits present" : "Missing files"}</span></div></div>
        <div class="card"><h3>Model artifacts</h3><div>${pill(status.artifact_files ? "ok" : "warn")} <span class="muted small">${status.artifact_files} artifact file(s) under artifacts/</span></div></div>
        <div class="card"><h3>Forecasting engine</h3><div>${pill(status.forecasting_engine?.status || "unknown")} <span class="muted small">${esc(status.forecasting_engine?.note || "")}</span></div></div>
        <div class="card"><h3>Last inference</h3><div>${jobStatusHtml(status.last_successful_forecast)}</div></div>
        <div class="card"><h3>Phase 5B</h3><div>${pill("warn")} <span class="muted small">${esc(status.phase5b_inference || "approval-gated")}</span></div></div>`;
    } else {
      document.getElementById("ov-status").innerHTML = emptyBox("System status endpoint unavailable");
    }
  }

  /* ---------------- Data Explorer ---------------- */
  async function dataExplorer(el) {
    el.innerHTML = `
      <div class="section-title">Datasets</div><div class="grid three" id="dx-datasets"></div>
      <div class="section-title">Series query</div>
      <div class="card">
        <div class="row3">
          <div class="field"><label>Split</label><select id="dx-split"><option value="train">train (2025-10 → 2026-08)</option><option value="val_aug">val_aug (2026-08)</option><option value="val_sep">val_sep (2026-09)</option></select></div>
          <div class="field"><label>Granularity</label><select id="dx-gran"><option value="hour">Hourly</option><option value="day">Daily</option><option value="raw">Raw 15-min (capped)</option></select></div>
          <div class="field"><label>Meter codes (comma-sep, optional)</label><input id="dx-meters" placeholder="e.g. XXX104380, XXX104544 — empty = all feeders (aggregated)"></div>
        </div>
        <div class="row3">
          <div class="field"><label>Start</label><input id="dx-start" type="datetime-local"></div>
          <div class="field"><label>End</label><input id="dx-end" type="datetime-local"></div>
          <div class="field" style="display:flex;align-items:flex-end"><button class="btn primary" id="dx-run">Run query</button></div>
        </div>
        <div id="dx-result"></div>
      </div>
      <div class="section-title">Feeder browser</div>
      <div class="card">
        <div class="row3">
          <div class="field"><label>Search (meter / substation / division / circle)</label><input id="fb-q" placeholder="e.g. XXX104380 or MALIPADA"></div>
          <div class="field"><label>Substation</label><select id="fb-sub"><option value="">All</option></select></div>
          <div class="field"><label>Division</label><select id="fb-div"><option value="">All</option></select></div>
        </div>
        <div class="row3">
          <div class="field"><label>Circle</label><select id="fb-circ"><option value="">All</option></select></div>
          <div class="field"><label>&nbsp;</label><label style="text-transform:none"><input type="checkbox" id="fb-cold"> Cold-start only</label></div>
        </div>
        <div id="fb-table"></div>
        <div id="fb-pager" style="margin-top:10px"></div>
      </div>
      <div class="section-title">Schema</div>
      <div class="card" id="dx-schema"></div>`;

    const cat = await get("/data/datasets");
    const dsList = cat.datasets || [];
    const groups = {};
    dsList.forEach((d) => { (groups[d.kind] = groups[d.kind] || []).push(d); });
    document.getElementById("dx-datasets").innerHTML = Object.entries(groups).map(([kind, ds]) => `
      <div class="card"><h3>${esc(kind)}</h3>
        ${ds.map((d) => `<div style="display:flex;justify-content:space-between;gap:8px;padding:4px 0;font-size:12.5px">
          <span class="mono">${esc(d.name)}</span>${pill(d.available ? "ok" : "err")}
        </div><div class="muted small" style="margin-bottom:6px">${d.available ? `${fmtInt(d.rows)} rows · ${d.columns?.length || 0} cols · ${shortTs(d.min_ts)?.slice(0,10)} → ${shortTs(d.max_ts)?.slice(0,10)}` : "missing"}</div>`).join("")}
      </div>`).join("");

    // Schema
    const split0 = document.getElementById("dx-split").value;
    loadSchema(split0);
    document.getElementById("dx-split").onchange = (e) => loadSchema(e.target.value);
    async function loadSchema(split) {
      try {
        const s = await get(`/data/schema?split=${split}`);
        document.getElementById("dx-schema").innerHTML = table(
          [{ key: "name", label: "Column" }, { key: "dtype", label: "Type" }],
          s.columns || []
        );
      } catch (e) { document.getElementById("dx-schema").innerHTML = errorBox(null, e); }
    }

    // Series
    document.getElementById("dx-run").onclick = async () => {
      const out = document.getElementById("dx-result");
      loading(out);
      const q = new URLSearchParams({
        split: document.getElementById("dx-split").value,
        granularity: document.getElementById("dx-gran").value,
      });
      const m = document.getElementById("dx-meters").value.trim();
      if (m) q.set("meter_codes", m);
      const st = document.getElementById("dx-start").value, en = document.getElementById("dx-end").value;
      if (st) q.set("start", st.replace("T", " "));
      if (en) q.set("end", en.replace("T", " "));
      try {
        const res = await get("/data/series?" + q.toString());
        renderSeries(res);
      } catch (e) { errorBox(out, e); }
    };
    function renderSeries(res) {
      const out = document.getElementById("dx-result");
      const note = res.truncated ? `<div class="pill warn" style="margin-bottom:8px">Truncated at ${fmtInt(res.row_limit)} rows — narrow filters or use aggregation</div>` : "";
      if (res.granularity === "raw" || res.granularity === "15m") {
        out.innerHTML = note + `<div class="muted small" style="margin-bottom:6px">${fmtInt(res.row_count)} rows</div>` +
          table([{ key: "METER_CODE", label: "Feeder" }, { key: "INTERVAL_END_TIME", label: "Interval end" }, { key: "kwh", label: "Int-kWh-I", num: true, html: (v) => fmt(v, 4) }], res.rows.slice(0, 500));
        return;
      }
      // aggregate client-side per bucket for chart when single meter or all
      const byBucket = {};
      res.rows.forEach((r) => { byBucket[r.bucket] = (byBucket[r.bucket] || 0) + r.kwh; });
      const pts = Object.keys(byBucket).sort().map((b) => [b.slice(0, 10) + " " + b.slice(11, 16), byBucket[b]]);
      out.innerHTML = note + `<div class="muted small" style="margin-bottom:6px">${fmtInt(res.row_count)} aggregated rows</div>
        <div id="dx-chart"></div>
        <div style="margin-top:10px">${table([{ key: "bucket", label: "Bucket" }, { key: "kwh", label: "kWh", num: true, html: (v) => fmt(v, 2) }, { key: "n_obs", label: "Obs", num: true }], res.rows.slice(0, 300))}</div>`;
      C.lineChart(document.getElementById("dx-chart"), { series: [{ name: "Demand", points: pts, fill: true }], height: 260, yFmt: (v) => fmt(v, 0) });
    }

    // Feeder browser
    const facets = await get("/data/feeders/facets");
    const fillSel = (id, vals) => { document.getElementById(id).innerHTML = "<option value=''>All</option>" + (vals || []).map((s) => `<option>${esc(s)}</option>`).join(""); };
    fillSel("fb-sub", facets.substations);
    fillSel("fb-div", facets.divisions);
    fillSel("fb-circ", facets.circles);
    let fbPage = 1;
    async function loadFeeders() {
      const q = new URLSearchParams({ page: fbPage, page_size: 50 });
      const s = document.getElementById("fb-q").value.trim();
      if (s) q.set("search", s);
      const sub = document.getElementById("fb-sub").value;
      if (sub) q.set("substation", sub);
      const div = document.getElementById("fb-div").value;
      if (div) q.set("division", div);
      const circ = document.getElementById("fb-circ").value;
      if (circ) q.set("circle", circ);
      if (document.getElementById("fb-cold").checked) q.set("cold_start_only", "true");
      const res = await get("/data/feeders?" + q.toString());
      document.getElementById("fb-table").innerHTML = table([
        { key: "METER_CODE", label: "Meter", html: (v, r) => `<a href="#/feeders?m=${esc(v)}" class="mono">${esc(v)}</a>` },
        { key: "substation", label: "Substation" }, { key: "division", label: "Division" }, { key: "circle", label: "Circle" },
        { key: "has_history", label: "History", html: (v) => v ? pill("ok") : pill("warn") },
        { key: "multiplying_factor", label: "MF", num: true },
      ], res.feeders);
      document.getElementById("fb-pager").innerHTML = `
        <span class="muted small">${fmtInt(res.total)} feeders · page ${res.page}/${res.n_pages}</span>
        <button class="btn sm" id="fb-prev" ${res.page <= 1 ? "disabled" : ""}>← Prev</button>
        <button class="btn sm" id="fb-next" ${res.page >= res.n_pages ? "disabled" : ""}>Next →</button>`;
      document.getElementById("fb-prev").onclick = () => { fbPage--; loadFeeders(); };
      document.getElementById("fb-next").onclick = () => { fbPage++; loadFeeders(); };
    }
    let deb;
    document.getElementById("fb-q").oninput = () => { clearTimeout(deb); deb = setTimeout(() => { fbPage = 1; loadFeeders(); }, 350); };
    document.getElementById("fb-sub").onchange = () => { fbPage = 1; loadFeeders(); };
    document.getElementById("fb-div").onchange = () => { fbPage = 1; loadFeeders(); };
    document.getElementById("fb-circ").onchange = () => { fbPage = 1; loadFeeders(); };
    document.getElementById("fb-cold").onchange = () => { fbPage = 1; loadFeeders(); };
    loadFeeders();
  }

  /* ---------------- Forecasting ---------------- */
  async function forecasting(el, params) {
    el.innerHTML = `
      <div class="grid two">
        <div class="card">
          <h3>New forecast job</h3>
          <div class="field"><label>Protocol</label>
            <select id="fc-protocol">
              <option value="fixed_origin">Protocol B — Fixed-origin (month-ahead, primary)</option>
              <option value="rolling_one_step">Protocol A — Rolling one-step (validation months only)</option>
            </select>
            <div class="muted small" id="fc-proto-note" style="margin-top:4px"></div>
          </div>
          <div class="field"><label>Model</label><select id="fc-model"></select><div class="muted small" id="fc-model-note" style="margin-top:4px"></div></div>
          <div class="row3">
            <div class="field"><label>Start (IST)</label><input id="fc-start" type="datetime-local" value="2026-10-01T00:00"></div>
            <div class="field"><label>End (exclusive)</label><input id="fc-end" type="datetime-local" value="2026-10-02T00:00"></div>
            <div class="field"><label>Feeder IDs (≤25, comma-sep)</label><input id="fc-feeders" placeholder="e.g. XXX104380"></div>
          </div>
          <div class="muted small" id="fc-est"></div>
          <div style="display:flex;gap:10px;margin-top:8px">
            <button class="btn primary" id="fc-submit">Generate forecast</button>
            <button class="btn" id="fc-cold">Insert cold-start feeders</button>
          </div>
          <div class="muted small" style="margin-top:10px">Models marked <span class="pill warn">unavailable</span> require Phase 5 artifacts — see Model Centre.</div>
        </div>
        <div class="card"><h3>Recent forecast jobs</h3><div id="fc-jobs"></div></div>
      </div>
      <div class="section-title">Results</div>
      <div id="fc-result"></div>`;

    const models = await get("/models").catch(() => ({ models: [] }));
    const modelList = models.models || [];
    const usable = modelList.filter((m) => m.status === "available");
    document.getElementById("fc-model").innerHTML = usable.map((m) => `<option value="${m.id}">${esc(m.name)}</option>`).join("");
    if (!usable.length) document.getElementById("fc-model").innerHTML = `<option value="">No models available</option>`;

    const protoNote = () => {
      const p = document.getElementById("fc-protocol").value;
      document.getElementById("fc-proto-note").textContent = p === "fixed_origin"
        ? "Protocol B: uses only data strictly before the start time. Valid for any window including October 2026."
        : "Protocol A: lag features may use actuals inside the window — only works inside val_aug/val_sep which contain ground truth.";
    };
    document.getElementById("fc-protocol").onchange = protoNote; protoNote();
    document.getElementById("fc-model").onchange = (e) => {
      const m = modelList.find((x) => x.id === e.target.value);
      document.getElementById("fc-model-note").textContent = m ? m.algorithm : "";
    };
    document.getElementById("fc-model").dispatchEvent(new Event("change"));

    // Prefill from feeder page
    const pre = state.forecastPrefill;
    if (pre) { document.getElementById("fc-feeders").value = pre; state.forecastPrefill = null; }

    document.getElementById("fc-cold").onclick = async () => {
      const cs = await get("/data/cold-start");
      const coldIds = cs.cold_start_meters || [];
      const cur = document.getElementById("fc-feeders").value.trim();
      const ids = [...new Set([...(cur ? cur.split(",").map((s) => s.trim()) : []), ...coldIds])];
      document.getElementById("fc-feeders").value = ids.join(", ");
      toast(`Inserted ${coldIds.length} cold-start feeder IDs`);
    };

    const estimate = () => {
      const st = document.getElementById("fc-start").value, en = document.getElementById("fc-end").value;
      const nf = document.getElementById("fc-feeders").value.split(",").map((s) => s.trim()).filter(Boolean).length;
      if (st && en && nf) {
        const days = (new Date(en) - new Date(st)) / 864e5;
        document.getElementById("fc-est").textContent = `≈ ${Math.round(days * 96 * nf).toLocaleString()} forecast intervals across ${nf} feeder(s)`;
      }
    };
    ["fc-start", "fc-end", "fc-feeders"].forEach((id) => document.getElementById(id).addEventListener("input", estimate));
    estimate();

    async function loadJobs() {
      const res = await get("/forecast/jobs?limit=20");
      const rows = res.jobs || [];
      document.getElementById("fc-jobs").innerHTML = rows.length ? table([
        { key: "id", label: "Job", html: (v) => `<span class="mono" title="Click row to inspect">${esc(v)}</span>` },
        { key: "params", label: "Model", html: (v) => esc(v?.model || "") },
        { key: "params", label: "Protocol", html: (v) => esc(v?.protocol || "") },
        { key: "created_at", label: "Created", html: (v) => shortTs(v) },
        { key: "status", label: "Status", html: (v, r) => r.status === "running" || r.status === "queued" ? `${pill(r.status)} <span class="spinner" style="width:12px;height:12px;display:inline-block;vertical-align:-2px"></span>` : pill(r.status) },
        { key: "error", label: "Error", html: (v) => v ? `<span class="small" style="color:var(--red)" title="${esc(v)}">${esc(String(v).slice(0, 70))}${String(v).length > 70 ? "…" : ""}</span>` : "—" },
      ], rows) : emptyBox("No forecast jobs yet");
      document.querySelectorAll("#fc-jobs tbody tr").forEach((tr, i) => {
        tr.style.cursor = "pointer";
        tr.onclick = () => loadJob(res.jobs[i].id);
      });
    }

    async function loadJob(id) {
      const out = document.getElementById("fc-result");
      loading(out);
      try {
        const job = await get(`/forecast/jobs/${id}`);
        if (job.status !== "succeeded") {
          out.innerHTML = `<div class="card">${jobStatusHtml(job)}<div class="muted" style="margin-top:8px">${esc(job.error || "Job has not completed yet.")}</div>
            <div class="progress" style="margin-top:10px"><div style="width:${(job.progress * 100) || 5}%"></div></div></div>`;
          if (job.status === "queued" || job.status === "running") setTimeout(() => loadJob(id), 3000);
          return;
        }
        const r = job.result;
        const res = await get(`/forecast/jobs/${id}/results?limit=20000`);
        const s = r.summary;
        // chart: hourly totals
        const hourly = {};
        res.rows.forEach((row) => {
          const h = row.INTERVAL_END_TIME.slice(0, 13);
          hourly[h] = (hourly[h] || 0) + row.pred_kwh_import;
        });
        const pts = Object.keys(hourly).sort().map((k) => [k.replace("T", " ").slice(5, 16), hourly[k]]);
        out.innerHTML = `
          <div class="grid kpi">
            ${kpi("Model", esc(r.model_name), esc(r.model))}
            ${kpi("Protocol", esc(r.protocol), "")}
            ${kpi("Rows", fmtInt(r.n_rows), `${r.n_feeders} feeders`)}
            ${kpi("Total predicted", fmt(s.total_predicted_kwh, 0) + " kWh", "")}
            ${kpi("Peak interval", fmt(s.peak_pred_kwh, 3) + " kWh", "")}
            ${kpi("Cold-start feeders", fmtInt(s.n_cold_start_feeders), r.cold_start_feeders?.length ? r.cold_start_feeders.join(", ") : "none")}
          </div>
          ${r.warnings?.length ? `<div style="margin:10px 0">${r.warnings.map((w) => `<div class="pill warn" style="margin:3px">${esc(w)}</div>`).join("")}</div>` : ""}
          <div class="grid two" style="margin-top:12px">
            <div class="card"><h3>Hourly predicted demand</h3><div id="fc-chart"></div></div>
            <div class="card"><h3>Per-feeder totals (top 15)</h3><div id="fc-perfeeder"></div></div>
          </div>
          <div class="card" style="margin-top:12px">
            <div style="display:flex;justify-content:space-between;align-items:center">
              <h3>Forecast rows</h3>
              <a class="btn sm teal" href="/api/v1/forecast/jobs/${id}/export.csv" download>Export CSV</a>
            </div>
            <div id="fc-rows"></div>
          </div>`;
        C.lineChart(document.getElementById("fc-chart"), { series: [{ name: "Predicted kWh", points: pts, fill: true }], height: 260, yFmt: (v) => fmt(v, 0) });
        document.getElementById("fc-perfeeder").innerHTML = table([
          { key: "METER_CODE", label: "Feeder" },
          { key: "total_kwh", label: "Total kWh", num: true, html: (v) => fmt(v, 0) },
          { key: "mean_kwh", label: "Mean", num: true, html: (v) => fmt(v, 3) },
          { key: "peak_kwh", label: "Peak", num: true, html: (v) => fmt(v, 3) },
        ], (s.per_feeder || []).slice(0, 15));
        document.getElementById("fc-rows").innerHTML = table([
          { key: "METER_CODE", label: "Feeder" },
          { key: "INTERVAL_END_TIME", label: "Interval end" },
          { key: "pred_kwh_import", label: "pred_kwh_import", num: true, html: (v) => fmt(v, 6) },
        ], res.rows.slice(0, 500)) + (res.row_count > 500 ? `<div class="muted small" style="margin-top:6px">Showing 500 of ${fmtInt(res.row_count)} rows — use CSV export for full data.</div>` : "");
      } catch (e) { errorBox(out, e); }
    }

    let submitting = false;
    document.getElementById("fc-submit").onclick = async () => {
      if (submitting) return;
      const feeders = document.getElementById("fc-feeders").value.split(",").map((s) => s.trim()).filter(Boolean);
      const bad = feeders.filter((f) => !/^[A-Za-z0-9_\-]{1,64}$/.test(f));
      if (bad.length) { toast(`Invalid feeder ID format: ${bad[0]}`, "err"); return; }
      const body = {
        model: document.getElementById("fc-model").value,
        protocol: document.getElementById("fc-protocol").value,
        start: document.getElementById("fc-start").value.replace("T", " ") + ":00",
        end: document.getElementById("fc-end").value.replace("T", " ") + ":00",
        feeder_ids: [...new Set(feeders)],
      };
      if (!body.model || !feeders.length) { toast("Select a model and at least one feeder", "err"); return; }
      const st = new Date(body.start), en = new Date(body.end);
      if (!(en > st)) { toast("End must be after start", "err"); return; }
      const days = (en - st) / 864e5;
      if (days > 92) { toast("Horizon limited to 92 days per job", "err"); return; }
      const estRows = Math.round(days * 96 * body.feeder_ids.length);
      if (estRows > 20000 || body.feeder_ids.length > 5) {
        const ok = await confirmDialog("Confirm forecast job",
          `<p>This job will compute <b>${fmtInt(estRows)}</b> predictions across <b>${body.feeder_ids.length}</b> feeder(s) using <b>${body.protocol}</b>. It runs in the background and may take a few minutes.</p>`,
          "Run forecast");
        if (!ok) return;
      }
      submitting = true;
      const btn = document.getElementById("fc-submit");
      btn.disabled = true; btn.textContent = "Submitting…";
      try {
        const job = await post("/forecast/jobs", body);
        toast(`Forecast job ${job.id} queued`);
        loadJobs();
        setTimeout(() => loadJob(job.id), 1500);
      } catch (e) { toast(e.message, "err"); }
      finally { submitting = false; btn.disabled = false; btn.textContent = "Generate forecast"; }
    };

    // Auto-refresh the jobs table while any job is queued/running; stops when the page unmounts.
    setInterval(() => {
      if (!document.getElementById("fc-jobs")) return;
      get("/forecast/jobs?limit=20").then((res) => {
        if (!document.getElementById("fc-jobs")) return;
        const active = (res.jobs || []).some((j) => j.status === "queued" || j.status === "running");
        if (active) loadJobs();
      }).catch(() => {});
    }, 8000);

    await loadJobs();
  }

  /* ---------------- Forecast Analysis ---------------- */
  async function forecastAnalysis(el) {
    el.innerHTML = `
      <div class="card">
        <h3>Completed forecast jobs</h3>
        <div class="field" style="max-width:520px"><label>Job</label><select id="fa-job"></select></div>
        <div id="fa-eval"></div>
      </div>
      <div class="section-title">Model comparison (verified results)</div>
      <div class="card" id="fa-compare"></div>
      <div class="empty-note" style="margin-top:14px">
        <b>Reporting constraint:</b> October 2026 is a test-key split. Forecast accuracy is only measurable on
        <code>val_aug</code>/<code>val_sep</code> windows (actuals available) or <code>rolling_one_step</code> jobs inside them.
        Generated October forecasts are predictions, not measured accuracy.
      </div>`;

    const [jobsRes, comp] = await Promise.all([get("/forecast/jobs?limit=100"), get("/models/comparison").catch(() => ({}))]);
    const done = (jobsRes.jobs || []).filter((j) => j.status === "succeeded");
    const sel = document.getElementById("fa-job");
    sel.innerHTML = done.length ? done.map((j) => `<option value="${j.id}">${esc(j.id)} · ${esc(j.params?.model)} · ${esc(j.params?.protocol)} · ${esc(j.params?.start || "")} → ${esc(j.params?.end || "")} · ${shortTs(j.created_at)}</option>`).join("") : `<option value="">No completed jobs</option>`;

    sel.onchange = async () => {
      const out = document.getElementById("fa-eval");
      if (!sel.value) { out.innerHTML = ""; return; }
      loading(out);
      try {
        const job = await get(`/forecast/jobs/${sel.value}`);
        const r = job.result;
        if (!r) { out.innerHTML = emptyBox("This job has no stored result summary."); return; }
        const ev = await get(`/forecast/jobs/${sel.value}/evaluation`);
        let metricsHtml;
        if (ev.available) {
          const m = ev.metrics;
          metricsHtml = `
            <div class="grid kpi" style="margin:12px 0">
              ${kpi("WAPE", fmtPct(m.wape), "lower is better")}
              ${kpi("MAE", fmt(m.mae, 4), "kWh")}
              ${kpi("RMSE", fmt(m.rmse, 4), "kWh")}
              ${kpi("Bias", fmt(m.bias, 4), `${fmt(m.relative_bias_pct, 2)}%`)}
              ${kpi("Rows scored", fmtInt(m.n_rows), `${m.n_feeders} feeders`)}
            </div>
            ${ev.per_feeder_head?.length ? `<h3>Worst feeders by WAPE</h3>${table([
              { key: "METER_CODE", label: "Feeder" },
              { key: "wape", label: "WAPE", num: true, html: (v) => v == null ? "—" : fmtPct(v) },
              { key: "mae", label: "MAE", num: true, html: (v) => fmt(v, 4) },
              { key: "bias", label: "Bias", num: true, html: (v) => fmt(v, 4) },
            ], ev.per_feeder_head.slice(0, 20))}` : ""}`;
        } else {
          metricsHtml = `<div class="empty-note" style="margin-top:12px">${esc(ev.reason)}</div>`;
        }
        out.innerHTML = `<div class="card" style="margin-top:12px"><h3>Job ${esc(sel.value)}</h3>
          <div class="muted small">${esc(r.model_name)} · ${esc(r.protocol)} · ${esc(r.start)} → ${esc(r.end)} · ${fmtInt(r.n_rows)} rows</div>
          ${metricsHtml}</div>`;
      } catch (e) { errorBox(out, e); }
    };
    if (done.length) sel.dispatchEvent(new Event("change"));

    const rows = [];
    (comp.baselines || []).forEach((b) => rows.push({ source: "Phase 2 baseline", ...b }));
    (comp.phase5_val_sep_models || []).forEach((b) => rows.push({ source: "Phase 5 (val_sep)", ...b }));
    let compareHtml = rows.length ? table([
      { key: "source", label: "Source" }, { key: "model", label: "Model" }, { key: "split", label: "Split" },
      { key: "wape", label: "WAPE", num: true, html: (v) => fmtPct(v) },
      { key: "mae", label: "MAE", num: true, html: (v) => fmt(v, 4) },
      { key: "rmse", label: "RMSE", num: true, html: (v) => fmt(v, 4) },
      { key: "bias", label: "Bias", num: true, html: (v) => fmt(v, 4) },
      { key: "peak_wape", label: "Peak WAPE", num: true, html: (v) => v == null ? "—" : fmtPct(v) },
    ], rows) : emptyBox("No verified evaluation results yet — run Phase 2/4/5 scripts.");
    if (comp.phase4 && comp.phase4.available === false) {
      compareHtml += `<div class="empty-note" style="margin-top:10px">Phase 4 experiment outputs are not present. <span class="mono">${esc(comp.phase4.run_command || "python scripts/run_phase4_experiments.py")}</span></div>`;
    }
    document.getElementById("fa-compare").innerHTML = compareHtml;
  }

  /* ---------------- Model Centre ---------------- */
  async function modelCentre(el) {
    el.innerHTML = `<div class="section-title">Models</div><div class="grid three" id="mc-models"></div>
      <div class="section-title">Verified evaluation results</div><div class="card" id="mc-eval"></div>
      <div class="section-title">Ensemble configuration</div><div class="card" id="mc-ens"></div>`;

    const [cat, ev] = await Promise.all([get("/models"), get("/evaluation/summary")]);
    const catModels = cat.models || [];
    document.getElementById("mc-models").innerHTML = catModels.map((m) => `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px">
          <h2 style="font-size:14.5px">${esc(m.name)}</h2>${pill(m.status)}
        </div>
        <div class="muted small" style="margin:4px 0 8px">${esc(m.algorithm)}</div>
        <div class="small"><span class="tag">${esc(m.kind)}</span> ${m.protocols ? m.protocols.map((p) => `<span class="tag">${esc(p)}</span>`).join(" ") : ""}</div>
        ${m.status !== "available" ? `<div class="pill warn" style="margin-top:8px">Unavailable — required trained artifacts not found.</div>` : ""}
        <div class="small muted" style="margin-top:8px">${esc(m.note || "")}</div>
        ${m.artifact_globs?.length ? `<div class="small mono muted" style="margin-top:6px">requires: ${m.artifact_globs.map(esc).join(", ")}</div>` : ""}
        ${m.artifacts?.length ? `<div class="small mono muted" style="margin-top:6px">${m.artifacts.map(esc).join("<br>")}</div>` : ""}
        ${m.ensemble_weights ? `<div class="small" style="margin-top:8px"><b>OOF weights:</b> <span class="mono">${esc(JSON.stringify(m.ensemble_weights))}</span></div>` : ""}
        <div class="small muted" style="margin-top:8px">${esc(m.config_section || "")}</div>
      </div>`).join("");

    // evaluation tables
    const p5tables = ev.phase5?.tables || {};
    let html = "";
    if (ev.baselines?.length) {
      html += `<h3 style="margin:14px 0 8px">Phase 2 baselines</h3>` + table([
        { key: "model", label: "Model" }, { key: "split", label: "Split" },
        { key: "wape", label: "WAPE", num: true, html: (v) => fmtPct(v) },
        { key: "mae", label: "MAE", num: true, html: (v) => fmt(v, 4) },
        { key: "rmse", label: "RMSE", num: true, html: (v) => fmt(v, 4) },
        { key: "bias", label: "Bias", num: true, html: (v) => fmt(v, 4) },
      ], ev.baselines);
    }
    for (const [name, t] of Object.entries(p5tables)) {
      if (t.available && t.rows?.length) {
        const cols = Object.keys(t.rows[0]).slice(0, 8);
        html += `<h3 style="margin:16px 0 8px">${esc(name.replace(/_/g, " "))}</h3>` + table(
          cols.map((c) => ({ key: c, label: c.replace(/_/g, " "), num: /wape|mae|rmse|bias|pct|weight|coverage|rate/.test(c), html: (v) => typeof v === "number" ? fmt(v, 4) : esc(v) })),
          t.rows.slice(0, 200)
        );
      }
    }
    document.getElementById("mc-eval").innerHTML = html || emptyBox("No evaluation tables found. Run Phase 2/4/5 scripts.");

    const p5 = cat.phase5_config || {};
    const cmds = cat.training_commands || {};
    const sections = [
      ["Known-feeder features", p5.known_feeder_features],
      ["LightGBM params", p5.base_lgbm_params],
      ["XGBoost params", p5.base_xgb_params],
      ["CatBoost params", p5.base_catboost_params],
      ["Ensemble components", p5.ensemble_components],
      ["Uncertainty", p5.uncertainty],
      ["Cold-start", p5.cold_start],
    ];
    document.getElementById("mc-ens").innerHTML = sections.map(([h, v]) => v ? `
      <h3 style="margin:10px 0 4px">${esc(h)}</h3>
      <pre class="mono" style="background:var(--bg-2);padding:10px;border-radius:8px;overflow-x:auto;font-size:11.5px">${esc(JSON.stringify(v, null, 1))}</pre>` : "").join("")
      + `<div class="muted small" style="margin-top:10px">Training commands: <span class="mono">${esc(cmds.phase4 || "")}</span> · <span class="mono">${esc(cmds.phase5 || "")}</span> · <span class="mono">${esc(cmds.october_inference || "")}</span></div>
         <div class="muted small">Phase 5B October inference: <b>${p5.enable_phase5b_inference ? "ENABLED" : "disabled (approval-gated)"}</b></div>`;
  }

  /* ---------------- Feeder Intelligence ---------------- */
  async function feederIntel(el, params) {
    const meter = params.get("m") || "";
    el.innerHTML = `
      <div class="card">
        <h3>Select feeder</h3>
        <div style="display:flex;gap:10px;max-width:720px">
          <input id="fi-search" placeholder="Search meter code, substation, division or circle…" value="${esc(meter)}" style="flex:1">
          <button class="btn" id="fi-go">Load</button>
        </div>
        <div class="row3" style="margin-top:10px">
          <div class="field"><label>Substation</label><select id="fi-sub"><option value="">All</option></select></div>
          <div class="field"><label>Division</label><select id="fi-div"><option value="">All</option></select></div>
          <div class="field"><label>Circle</label><select id="fi-circ"><option value="">All</option></select></div>
        </div>
        <div id="fi-results" class="muted small" style="margin-top:6px"></div>
      </div>
      <div id="fi-body" style="margin-top:14px"></div>`;

    // Populate filter selects; choosing one fills the search box (backend search
    // matches METER_CODE, substation, division and circle).
    get("/data/feeders/facets").then((facets) => {
      const fill = (id, vals) => { const s = document.getElementById(id); if (s) s.innerHTML = "<option value=''>All</option>" + (vals || []).map((v) => `<option>${esc(v)}</option>`).join(""); };
      fill("fi-sub", facets.substations); fill("fi-div", facets.divisions); fill("fi-circ", facets.circles);
      ["fi-sub", "fi-div", "fi-circ"].forEach((id) => {
        const s = document.getElementById(id);
        if (s) s.onchange = () => { if (s.value) { document.getElementById("fi-search").value = s.value; search(s.value); } };
      });
    }).catch(() => {});

    async function loadFeeder(code) {
      const body = document.getElementById("fi-body");
      loading(body);
      try {
        const [stats, series, cold] = await Promise.all([
          get(`/data/feeders/${encodeURIComponent(code)}/stats`),
          get(`/data/feeders/${encodeURIComponent(code)}/series?granularity=day&limit_days=120`),
          get("/data/cold-start"),
        ]);
        const isCold = (cold.cold_start_meters || []).includes(code);
        const master = await get(`/data/feeders?search=${encodeURIComponent(code)}&page_size=5`);
        const meta = (master.feeders || []).find((f) => f.METER_CODE === code) || {};
        const noHistory = !stats.n_obs;
        const pts = (series.rows || []).map((r) => [String(r.bucket || "").slice(0, 10), r.kwh]);
        const hrs = (stats.hourly_profile || []).map((h) => [String(h.hour).padStart(2, "0") + ":00", h.mean_kwh]);
        body.innerHTML = `
          ${noHistory ? `<div class="empty-note" style="margin-bottom:14px"><div class="big">❄</div><div><b>Cold-start feeder.</b> ${esc(code)} has no historical consumption records in the training or validation splits, so demand statistics and profiles are unavailable. Forecasts use the existing hierarchical fallback (sibling feeders from the same substation/division). Zero values are <b>not</b> assumed.</div></div>` : ""}
          <div class="card" style="margin-bottom:14px">
            <h3>Feeder information</h3>
            <div class="grid three">
              <div class="small"><span class="muted">Meter code</span><br><b class="mono">${esc(code)}</b></div>
              <div class="small"><span class="muted">Substation</span><br>${esc(meta.substation || "—")}</div>
              <div class="small"><span class="muted">Division / Circle</span><br>${esc(meta.division || "—")} / ${esc(meta.circle || "—")}</div>
              <div class="small"><span class="muted">Historical data</span><br>${meta.has_history === false || noHistory ? pill("warn") + " none" : pill("ok") + " available"}</div>
              <div class="small"><span class="muted">Cold-start</span><br>${isCold ? pill("warn") + " yes — fallback strategy" : pill("ok") + " no"}</div>
              <div class="small"><span class="muted">Multiplying factor</span><br>${meta.multiplying_factor ?? "—"}</div>
            </div>
          </div>
          <div class="grid kpi">
            ${kpi("Feeder", esc(code), `${esc(meta.substation || "—")} · ${esc(meta.division || "—")} · ${esc(meta.circle || "—")}`)}
            ${kpi("Status", isCold ? "Cold-start" : "Known", isCold ? "no train/val history — hierarchy fallback" : "", isCold ? "" : "")}
            ${kpi("Observations", fmtInt(stats.n_obs), `${shortTs(stats.first_ts)?.slice(0,10)} → ${shortTs(stats.last_ts)?.slice(0,10)}`)}
            ${kpi("Mean demand", fmt(stats.mean_kwh, 4) + " kWh", "per 15-min interval")}
            ${kpi("Peak (p95)", fmt(stats.p95_kwh, 3) + " kWh", `max ${fmt(stats.max_kwh, 3)}`)}
            ${kpi("Zero-demand", fmtPct(stats.zero_frac), "fraction of intervals")}
          </div>
          <div class="grid two" style="margin-top:14px">
            <div class="card"><h3>Recent daily demand (last ${(series.rows || []).length} days)</h3><div id="fi-series"></div></div>
            <div class="card"><h3>Average hourly profile</h3><div id="fi-hourly"></div></div>
          </div>
          <div class="card" style="margin-top:14px;display:flex;gap:10px;align-items:center">
            <span class="muted small">Forecast this feeder:</span>
            <button class="btn teal sm" id="fi-forecast">Open in Forecasting Centre →</button>
            ${isCold ? `<span class="pill warn">cold-start strategy applies</span>` : ""}
          </div>`;
        C.lineChart(document.getElementById("fi-series"), { series: [{ name: "Daily kWh", points: pts, fill: true }], height: 240, yFmt: (v) => fmt(v, 0) });
        C.barChart(document.getElementById("fi-hourly"), { labels: hrs.map((h) => h[0]), values: hrs.map((h) => h[1]), height: 240, fmt: (v) => fmt(v, 2) });
        document.getElementById("fi-forecast").onclick = () => {
          state.forecastPrefill = code;
          location.hash = "#/forecast";
        };
      } catch (e) { errorBox(body, e); }
    }

    async function search(q) {
      const res = document.getElementById("fi-results");
      if (!q.trim()) { res.innerHTML = ""; return; }
      const r = await get(`/data/feeders?search=${encodeURIComponent(q.trim())}&page_size=8`);
      res.innerHTML = (r.feeders || []).map((f) => `<a href="#" class="mono" data-m="${esc(f.METER_CODE)}" style="color:var(--teal-2);margin-right:10px">${esc(f.METER_CODE)}</a>`).join("") || "no matches";
      res.querySelectorAll("a").forEach((a) => a.onclick = (ev) => { ev.preventDefault(); document.getElementById("fi-search").value = a.dataset.m; loadFeeder(a.dataset.m); });
    }
    document.getElementById("fi-go").onclick = () => loadFeeder(document.getElementById("fi-search").value.trim());
    document.getElementById("fi-search").addEventListener("keydown", (e) => { if (e.key === "Enter") loadFeeder(e.target.value.trim()); });
    let deb;
    document.getElementById("fi-search").addEventListener("input", (e) => { clearTimeout(deb); deb = setTimeout(() => search(e.target.value), 300); });
    if (meter) { loadFeeder(meter); search(meter); }
  }

  /* ---------------- Explainability ---------------- */
  function shapUnavailableHtml(rep) {
    return `<div class="empty-note"><div class="big">∅</div>
      <div><b>SHAP explainability outputs are not available.</b></div>
      <div class="muted" style="margin-top:6px">${esc(rep?.reason || "No explainability outputs found.")}</div>
      <div class="muted small" style="margin-top:8px">Setup: <span class="mono">python scripts/run_phase5_experiments.py</span> (requires the Phase 5A explainability step and a working SHAP/LightGBM environment).</div>
      <div class="muted small" style="margin-top:6px">${esc(rep?.disclaimer || "SHAP values represent model attribution, not causal relationships.")}</div>
    </div>`;
  }
  function renderShapReport(rep, container) {
    const top = rep.global_feature_importance || [];
    container.innerHTML = `
      <h3>Model explained: <span class="mono">${esc(rep.model_explained || "—")}</span></h3>
      <div class="muted small" style="margin-bottom:10px">${esc(JSON.stringify(rep.sampling_procedure || {}))}</div>
      <div class="grid two">
        <div><h3>Global feature importance (mean |SHAP|)</h3><div id="ex-global"></div></div>
        <div><h3>Peak-hours (18–22 IST) importance</h3><div id="ex-peak"></div></div>
      </div>
      <h3 style="margin-top:16px">Top 15 global drivers</h3>
      ${table([{ key: "feature", label: "Feature" }, { key: "mean_abs_shap", label: "Mean |SHAP|", num: true, html: (v) => fmt(v, 4) }, { key: "mean_signed_shap", label: "Mean SHAP", num: true, html: (v) => fmt(v, 4) }, { key: "shap_share_pct", label: "Share %", num: true, html: (v) => fmt(v, 2) }, { key: "peak_mean_abs_shap", label: "Peak |SHAP|", num: true, html: (v) => fmt(v, 4) }], rep.top_15_global)}
      ${rep.cold_start_top_15?.length ? `<h3 style="margin-top:16px">Cold-start model top drivers</h3>${table([{ key: "feature", label: "Feature" }, { key: "mean_abs_shap", label: "Mean |SHAP|", num: true, html: (v) => fmt(v, 4) }, { key: "shap_share_pct", label: "Share %", num: true, html: (v) => fmt(v, 2) }], rep.cold_start_top_15)}` : ""}
      ${rep.representative_feeders?.length ? `<h3 style="margin-top:16px">Representative feeders</h3>${rep.representative_feeders.map((f) => `
        <div class="card" style="margin-bottom:10px"><b class="mono">${esc(f.METER_CODE)}</b> <span class="muted small">mean pred ${fmt(f.mean_pred_kwh, 3)} kWh · ${f.sample_rows} rows</span>
        <div style="margin-top:8px">${(f.top_5_drivers || []).map((d) => `<span class="tag" title="SHAP ${fmt(d.mean_abs_shap, 4)}">${esc(d.feature)}</span>`).join(" ")}</div></div>`).join("")}` : ""}`;
    C.rankBars(document.getElementById("ex-global"), top.map((r) => ({ label: r.feature, value: r.mean_abs_shap })));
    const peak = rep.top_15_peak_hours || [];
    C.rankBars(document.getElementById("ex-peak"), peak.map((r) => ({ label: r.feature, value: r.mean_abs_shap })));
  }
  async function explainability(el) {
    el.innerHTML = `<div class="card" id="ex-body"><div class="spinner"></div></div>
      <div class="card" style="margin-top:14px">
        <h3>Feeder-level explanation</h3>
        <div style="display:flex;gap:10px;max-width:560px">
          <input id="ex-feeder" placeholder="Meter code, e.g. XXX104380" style="flex:1">
          <button class="btn" id="ex-go">Explain</button>
        </div>
        <div id="ex-feeder-out" style="margin-top:10px"></div>
      </div>
      <div class="empty-note" style="margin-top:14px"><b>Note:</b> SHAP values represent <b>model attribution</b>, not causal relationships. Explanations are computed by the Phase 5A pipeline (<code>src/evaluation/explainability.py</code>) and are read-only.</div>`;
    const body = document.getElementById("ex-body");
    try {
      const rep = await get("/explainability/global");
      if (!rep.available) { body.innerHTML = shapUnavailableHtml(rep); }
      else renderShapReport(rep, body);
    } catch (e) { body.innerHTML = `<div class="empty-note"><div class="big">⚠</div><div><b>Explainability lookup failed.</b> ${esc(e.message || e)}</div><div class="muted small" style="margin-top:6px">This is a retrieval error, not missing artifacts — retry or check System Health.</div></div>`; }

    document.getElementById("ex-go").onclick = async () => {
      const code = document.getElementById("ex-feeder").value.trim();
      const out = document.getElementById("ex-feeder-out");
      if (!code) return;
      loading(out);
      try {
        const r = await get(`/explainability/feeder/${encodeURIComponent(code)}`);
        if (!r.available) { out.innerHTML = shapUnavailableHtml(r); return; }
        const drivers = r.top_drivers || r.feature_importance || r.drivers || [];
        out.innerHTML = `<div class="muted small" style="margin-bottom:6px">${esc(r.disclaimer || "SHAP values represent model attribution, not causal relationships.")}</div>` +
          (drivers.length ? table([{ key: "feature", label: "Feature" }, { key: "mean_abs_shap", label: "Mean |SHAP|", num: true, html: (v) => fmt(v, 4) }], drivers.slice(0, 20)) : `<pre class="mono" style="font-size:11px">${esc(JSON.stringify(r, null, 1).slice(0, 3000))}</pre>`);
      } catch (e) { errorBox(out, e); }
    };
  }

  /* ---------------- Anomaly Detection ---------------- */
  async function anomalies(el) {
    el.innerHTML = `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px">
          <div><h3>Anomaly scan</h3><div class="muted small">Pre-cutoff diagnostic flags from <code>src/evaluation/anomaly_detection.py</code></div></div>
          <div style="display:flex;gap:8px;align-items:center">
            <input id="an-cutoff" type="datetime-local" style="width:220px" title="Cutoff (optional)">
            <span id="an-scan-state"></span>
            <button class="btn primary sm" id="an-run">Run scan</button>
            <label class="small muted"><input type="checkbox" id="an-flagged"> flagged only</label>
          </div>
        </div>
        <div id="an-summary" style="margin-top:12px"></div>
      </div>
      <div class="card" style="margin-top:14px"><div id="an-table"></div><div id="an-pager" style="margin-top:10px"></div></div>
      <div class="empty-note" style="margin-top:14px"><b>Important:</b> anomaly flags are diagnostic patterns (missing data, zero streaks, level shifts, spikes, peak-ratio shifts). They do <b>not</b> confirm electrical faults or equipment failure.</div>`;

    let page = 1, flaggedOnly = false, lastPayload = null;
    async function load() {
      const q = new URLSearchParams({ page, page_size: 100 });
      if (flaggedOnly) q.set("flagged_only", "true");
      const res = await get("/anomalies?" + q.toString());
      lastPayload = res;
      const s = document.getElementById("an-summary");
      if (res.available) {
        const sum = res.summary || {};
        s.innerHTML = `<div class="grid kpi">
          ${kpi("Feeder anomalies", fmtInt(res.flagged_feeders ?? sum.anomalous_feeders_flagged ?? "—"), `of ${fmtInt(res.total_feeders ?? sum.total_feeders_audited ?? "—")} audited`) }
          ${kpi("Anomalous %", fmt(res.flagged_pct ?? sum.anomalous_feeder_pct, 2) + "%", "")}
          ${kpi("Source", res.source === "phase5" ? "Phase 5A report" : "On-demand scan", res.cutoff ? `cutoff ${shortTs(res.cutoff)}` : "")}
        </div>` + (sum.flag_breakdown ? `<div style="margin-top:10px">${Object.entries(sum.flag_breakdown).map(([k, v]) => `<span class="tag" style="margin:2px">${esc(k.replace("flag_", ""))}: ${v}</span>`).join("")}</div>` : "");
      } else {
        s.innerHTML = emptyBox(res.reason || "No anomaly data available");
      }
      const cols = res.feeders?.length ? Object.keys(res.feeders[0]) : [];
      const pick = cols.filter((c) => !c.startsWith("_")).slice(0, 12);
      document.getElementById("an-table").innerHTML = table(
        pick.map((c) => ({ key: c, label: c.replace(/_/g, " "), num: typeof res.feeders[0]?.[c] === "number", html: (v) => typeof v === "number" ? fmt(v, 3) : esc(v) })),
        res.feeders || []
      );
      document.getElementById("an-pager").innerHTML = res.total > 100 ? `
        <span class="muted small">${fmtInt(res.total)} rows · page ${page}</span>
        <button class="btn sm" id="an-prev" ${page <= 1 ? "disabled" : ""}>← Prev</button>
        <button class="btn sm" id="an-next" ${page * 100 >= res.total ? "disabled" : ""}>Next →</button>` : "";
      const pv = document.getElementById("an-prev"), nx = document.getElementById("an-next");
      if (pv) pv.onclick = () => { page--; load(); };
      if (nx) nx.onclick = () => { page++; load(); };
    }
    let scanning = false;
    function setScanState(msg) {
      const elx = document.getElementById("an-scan-state");
      if (elx) elx.innerHTML = msg ? `<span class="pill info">${esc(msg)}</span>` : "";
    }
    document.getElementById("an-flagged").onchange = (e) => { flaggedOnly = e.target.checked; page = 1; load(); };
    document.getElementById("an-run").onclick = async () => {
      if (scanning) return;
      const cutoff = document.getElementById("an-cutoff").value;
      const btn = document.getElementById("an-run");
      btn.disabled = true;
      try {
        const job = await post("/anomalies/run", { cutoff: cutoff ? cutoff.replace("T", " ") + ":00" : null });
        toast(`Anomaly scan job ${job.id} queued`);
        scanning = true;
        setScanState("scan running…");
        pollAnomalyJob(job.id);
      } catch (e) { toast(e.message, "err"); btn.disabled = false; }
    };
    async function pollAnomalyJob(id) {
      try {
        const job = await get(`/forecast/jobs/${id}`);
        if (job.status === "succeeded") { toast("Anomaly scan complete"); scanning = false; setScanState(""); document.getElementById("an-run").disabled = false; load(); return; }
        if (job.status === "failed") { toast("Anomaly scan failed: " + (job.error || ""), "err"); scanning = false; setScanState("scan failed"); document.getElementById("an-run").disabled = false; return; }
        setScanState(`scan ${job.status} (${Math.round((job.progress || 0) * 100)}%)`);
        setTimeout(() => pollAnomalyJob(id), 4000);
      } catch (e) { scanning = false; setScanState(""); document.getElementById("an-run") && (document.getElementById("an-run").disabled = false); }
    }
    load().catch((e) => { document.getElementById("an-table").innerHTML = errorBox(null, e); });
  }

  /* ---------------- Reports ---------------- */
  async function reports(el) {
    el.innerHTML = `
      <div class="grid two">
        <div class="card"><h3>Generate report</h3>
          <div class="field"><label>Report type</label>
            <select id="rp-kind">
              <option value="evaluation_summary">Evaluation summary (verified metrics)</option>
              <option value="system_snapshot">System snapshot</option>
              <option value="forecast_summary">Forecast summary (requires job)</option>
            </select></div>
          <div class="field" id="rp-job-wrap" style="display:none"><label>Forecast job ID</label>
            <select id="rp-job"></select></div>
          <button class="btn primary" id="rp-gen">Generate</button>
          <div class="muted small" style="margin-top:8px">Reports contain aggregated results only — never raw training records.</div>
        </div>
        <div class="card"><h3>Existing reports</h3><div id="rp-list"></div></div>
      </div>`;

    const jobs = await get("/forecast/jobs?limit=100").catch(() => ({ jobs: [] }));
    const done = (jobs.jobs || []).filter((j) => j.status === "succeeded");
    document.getElementById("rp-job").innerHTML = done.map((j) => `<option value="${j.id}">${esc(j.id)} · ${esc(j.params?.model)}</option>`).join("") || `<option value="">No completed jobs</option>`;
    document.getElementById("rp-kind").onchange = (e) => {
      document.getElementById("rp-job-wrap").style.display = e.target.value === "forecast_summary" ? "" : "none";
    };

    async function loadList() {
      const res = await get("/reports");
      const reps = res.reports || [];
      document.getElementById("rp-list").innerHTML = reps.length ? reps.map((r) => `
        <div class="card" style="margin-bottom:10px;padding:12px">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <div><b>${esc(r.kind)}</b> <span class="muted small mono">${esc(r.id)}</span><div class="muted small">${shortTs(r.created_at)}${r.job_id ? " · job " + esc(r.job_id) : ""}</div></div>
            <div style="display:flex;gap:6px">${(r.files || []).map((f) => `<a class="btn sm" href="/api/v1/reports/${esc(r.id)}/files/${esc(f)}" target="_blank">${esc(f)}</a>`).join("")}</div>
          </div>
        </div>`).join("") : emptyBox("No reports generated yet");
    }
    let generating = false;
    document.getElementById("rp-gen").onclick = async () => {
      if (generating) return;
      const kind = document.getElementById("rp-kind").value;
      const body = { kind };
      if (kind === "forecast_summary") body.job_id = document.getElementById("rp-job").value;
      if (kind === "forecast_summary" && !body.job_id) { toast("Select a forecast job", "err"); return; }
      const btn = document.getElementById("rp-gen");
      generating = true; btn.disabled = true; btn.textContent = "Generating…";
      try {
        const r = await post("/reports", body, { timeout: 120000 });
        toast(`Report ${r.id} generated`);
        loadList();
      } catch (e) { toast(e.message, "err"); }
      finally { generating = false; btn.disabled = false; btn.textContent = "Generate"; }
    };
    loadList();
  }

  /* ---------------- System Health ---------------- */
  async function systemHealth(el) {
    el.innerHTML = `<div class="section-title">Core application</div><div class="grid kpi" id="sh-core"></div>
      <div class="section-title">Model &amp; artifact availability</div><div class="grid kpi" id="sh-models"></div>
      <div class="section-title">Optional dependency health</div>
      <div class="card"><div id="sh-diag"></div></div>
      <div class="section-title">Recent jobs</div>
      <div class="card"><div id="sh-jobs"></div></div>`;

    const [status, diag, jobs] = await Promise.all([get("/system/status"), get("/system/diagnostics"), get("/system/jobs?limit=50")]);
    const importFails = diag.import_failures || [];
    const optFailCount = importFails.length;
    const unavailableModels = (status.models_unavailable || []).length;
    const overall = status.datasets_ready && optFailCount === 0 && unavailableModels === 0 ? "Operational"
      : status.datasets_ready ? "Operational with limitations" : "Degraded";

    document.getElementById("sh-core").innerHTML = [
      kpi("Overall status", overall, overall === "Operational" ? "all checks passed" : "core API works; see limitations below", overall === "Operational" ? "" : "warn"),
      kpi("API", "Operational", `${status.service} v${status.version} · ${status.api_version || "v1"}`),
      kpi("Python", status.python, status.platform),
      kpi("Datasets", status.datasets_ready ? "Ready" : "Incomplete", `test keys match expected: ${status.test_keys_match_expected}`),
      kpi("Data access", status.datasets_ready ? "OK" : "Check data files", "Polars/DuckDB queries verified via /api/v1/data/*"),
    ].join("");

    document.getElementById("sh-models").innerHTML = [
      kpi("Baseline models", fmtInt((status.models_available || []).length), (status.models_available || []).join(", ") || "none — fit inside forecast jobs"),
      kpi("ML models (Phase 5)", fmtInt(unavailableModels) + " unavailable", "require trained artifacts — see Model Centre"),
      kpi("Artifact files", fmtInt(status.artifact_files), Object.entries(status.artifact_counts || {}).map(([k, v]) => `${k}:${v}`).join(" ")),
      kpi("Optional import failures", fmtInt(optFailCount), optFailCount ? "does not block baseline forecasting" : "none"),
      kpi("Forecasting engine", status.forecasting_engine?.status || "unknown", status.forecasting_engine?.note || ""),
      kpi("Last successful inference", status.last_successful_forecast ? shortTs(status.last_successful_forecast.finished_at || status.last_successful_forecast.created_at) : "never", status.last_successful_forecast ? `${status.last_successful_forecast.id} · ${status.last_successful_forecast.params?.model || ""}` : "no completed forecast jobs"),
    ].join("");

    const CORE_PKGS = new Set(["numpy", "scipy", "pandas", "polars", "duckdb", "fastapi", "uvicorn", "pydantic", "pyarrow"]);
    document.getElementById("sh-diag").innerHTML = `
      <h3>Packages</h3>
      ${table([
        { key: "package", label: "Package" }, { key: "installed_version", label: "Version" },
        { key: "importable", label: "Import", html: (v) => v ? pill("ok") : pill("err") },
        { key: "core", label: "Required for core", html: (v, r) => CORE_PKGS.has(r.package) ? pill("ok") : `<span class="muted small">optional</span>` },
        { key: "import_error", label: "Error", html: (v) => v ? `<span class="small muted">${esc(String(v).slice(0, 90))}</span>` : "—" },
      ], diag.packages)}
      <h3 style="margin-top:14px">Configuration</h3>
      ${table([{ key: "k", label: "Setting" }, { key: "v", label: "Value" }], Object.entries(diag.config || {}).map(([k, v]) => ({ k, v: String(v) })))}
      <div class="muted small" style="margin-top:10px">${(diag.notes || []).map(esc).join("<br>")}</div>`;

    const jobList = jobs.jobs || [];
    document.getElementById("sh-jobs").innerHTML = jobList.length ? table([
      { key: "id", label: "Job", html: (v) => `<span class="mono">${esc(v)}</span>` },
      { key: "type", label: "Type" },
      { key: "status", label: "Status", html: (v, r) => jobStatusHtml(r) },
      { key: "created_at", label: "Created", html: (v) => shortTs(v) },
      { key: "error", label: "Error", html: (v) => v ? `<span class="small" style="color:var(--red)">${esc(String(v).slice(0, 80))}</span>` : "—" },
    ], jobList) : emptyBox("No jobs recorded");
  }

  window.GPPages = { overview, dataExplorer, forecasting, forecastAnalysis, modelCentre, feederIntel, explainability, anomalies, reports, systemHealth, state };
})();
