/* GridPulse AI — SPA router & layout */
(function () {
  const ROUTES = [
    { hash: "overview", title: "Overview", icon: "📊", crumb: "GridPulse AI / Overview", render: window.GPPages.overview },
    { hash: "data", title: "Data Explorer", icon: "🗄️", crumb: "GridPulse AI / Data / Explorer", render: window.GPPages.dataExplorer },
    { hash: "forecast", title: "Forecasting Centre", icon: "🎯", crumb: "GridPulse AI / Forecasting", render: window.GPPages.forecasting },
    { hash: "analysis", title: "Forecast Analysis", icon: "📈", crumb: "GridPulse AI / Forecasting / Analysis", render: window.GPPages.forecastAnalysis },
    { hash: "models", title: "Model Centre", icon: "🧠", crumb: "GridPulse AI / Models", render: window.GPPages.modelCentre },
    { hash: "feeders", title: "Feeder Intelligence", icon: "🏭", crumb: "GridPulse AI / Feeders", render: window.GPPages.feederIntel },
    { hash: "explain", title: "Explainability", icon: "🔍", crumb: "GridPulse AI / Explainability", render: window.GPPages.explainability },
    { hash: "anomalies", title: "Anomaly Detection", icon: "🚨", crumb: "GridPulse AI / Anomalies", render: window.GPPages.anomalies },
    { hash: "reports", title: "Reports", icon: "📄", crumb: "GridPulse AI / Reports", render: window.GPPages.reports },
    { hash: "health", title: "System Health", icon: "🩺", crumb: "GridPulse AI / System", render: window.GPPages.systemHealth },
  ];

  const nav = document.getElementById("nav");
  nav.innerHTML = ROUTES.map((r) => `<a class="nav-item" href="#/${r.hash}" data-route="${r.hash}"><span class="ico">${r.icon}</span>${r.title}</a>`).join("");

  document.getElementById("nav-toggle").onclick = () => document.getElementById("sidebar").classList.toggle("open");
  nav.addEventListener("click", () => document.getElementById("sidebar").classList.remove("open"));

  function currentRoute() {
    const hash = (location.hash || "#/overview").replace(/^#\/?/, "").split("?")[0];
    return ROUTES.find((r) => r.hash === hash) || ROUTES[0];
  }
  function currentParams() {
    const q = (location.hash || "").split("?")[1] || "";
    return new URLSearchParams(q);
  }

  async function pollHealth() {
    const pill = document.getElementById("api-pill");
    try {
      const h = await fetch("/api/v1/health").then((r) => r.json());
      pill.className = "pill ok";
      pill.textContent = "● API " + h.status;
    } catch (_) {
      pill.className = "pill err";
      pill.textContent = "● API unreachable";
    }
  }

  async function route() {
    const r = currentRoute();
    document.querySelectorAll(".nav-item").forEach((a) => a.classList.toggle("active", a.dataset.route === r.hash));
    document.getElementById("page-title").textContent = r.title;
    document.getElementById("breadcrumb").textContent = r.crumb;
    const content = document.getElementById("content");
    content.innerHTML = `<div class="spinner"></div>`;
    try {
      await r.render(content, currentParams());
    } catch (e) {
      content.innerHTML = "";
      const box = document.createElement("div");
      box.className = "empty-note";
      box.innerHTML = `<div class="big">⚠</div><div><b>Page error:</b> ${esc(e.message || e)}</div>`;
      content.appendChild(box);
    }
    window.scrollTo(0, 0);
  }

  window.addEventListener("hashchange", route);
  pollHealth();
  setInterval(pollHealth, 30000);
  route();
})();
