"""Local GridPulse dashboard and lightweight project status API."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

from src.utils.config import load_config

app = FastAPI(title="GridPulse AI", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "GridPulse AI"}


@app.get("/api/data-status")
def data_status() -> dict[str, object]:
    cfg = load_config()
    paths = {
        "feeder master": cfg.reference_file,
        "training data": cfg.train_dir,
        "August validation": cfg.val_aug_path,
        "September validation": cfg.val_sep_path,
        "October test keys": cfg.test_path,
    }
    return {
        "data_root": str(cfg.data_root),
        "items": [
            {"name": name, "path": str(path), "available": path.exists()}
            for name, path in paths.items()
        ],
    }


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>GridPulse AI</title><style>
*{box-sizing:border-box}body{margin:0;background:#08131d;color:#e6f0f3;font:16px system-ui,Segoe UI,sans-serif}
main{max-width:980px;margin:8vh auto;padding:24px}.eyebrow{color:#59d6bd;text-transform:uppercase;letter-spacing:.14em;font-size:12px}
h1{font-size:clamp(36px,7vw,64px);margin:8px 0}.sub{color:#9bb0bc}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-top:30px}
article{background:#102331;border:1px solid #23404d;border-radius:14px;padding:20px}article h2{font-size:17px;margin:0 0 12px}.value{font-size:23px;color:#59d6bd}.muted{color:#9bb0bc;font-size:13px;overflow-wrap:anywhere}
</style></head><body><main><div class="eyebrow">Odisha grid forecasting</div><h1>GridPulse AI</h1>
<p class="sub">Local project dashboard · API status and dataset readiness</p><div class="grid" id="cards"><article><h2>Backend</h2><div class="value">Connecting…</div></article></div></main>
<script>async function load(){const root=document.querySelector('#cards');try{const [health,data]=await Promise.all([fetch('/api/health').then(r=>r.json()),fetch('/api/data-status').then(r=>r.json())]);root.innerHTML=`<article><h2>API</h2><div class="value">${health.status}</div><div class="muted">${health.service}</div></article>`+data.items.map(x=>`<article><h2>${x.name}</h2><div class="value">${x.available?'Ready':'Missing'}</div><div class="muted">${x.path}</div></article>`).join('')}catch(e){root.innerHTML='<article><h2>API</h2><div class="value">Unavailable</div></article>'}}load();</script></body></html>"""
