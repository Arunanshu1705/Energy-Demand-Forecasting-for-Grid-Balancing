"""Report generation service: JSON/CSV/PDF exports built from real backend results."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

from src.utils.paths import ensure_dir, ensure_parent_dir

from backend.app.deps import get_config
from backend.app.services import catalog_service, forecast_service, system_service

REPORTS_DIR = "reports/api"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_\-\.]{1,128}$")


def _reports_root() -> Path:
    cfg = get_config()
    return ensure_dir(cfg.outputs_dir / REPORTS_DIR)


def _write_pdf(path: Path, title: str, sections: list[tuple[str, list[str]]]) -> None:
    """Render a simple text-based PDF report via matplotlib (no external deps)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.patch.set_facecolor("#0b1520")
        y = 0.96
        fig.text(0.06, y, title, fontsize=18, color="#7de8d0", fontweight="bold")
        y -= 0.04
        fig.text(0.06, y, f"Generated: {datetime.now().isoformat(sep=' ')} | GridPulse AI", fontsize=9, color="#9bb0bc")
        y -= 0.03
        max_lines = 46
        for heading, lines in sections:
            if y < 0.08:
                pdf.savefig(fig)
                plt.close(fig)
                fig = plt.figure(figsize=(8.27, 11.69))
                fig.patch.set_facecolor("#0b1520")
                y = 0.96
            fig.text(0.06, y, heading, fontsize=12, color="#e6f0f3", fontweight="bold")
            y -= 0.025
            for line in lines[:max_lines]:
                if y < 0.05:
                    break
                fig.text(0.08, y, str(line)[:140], fontsize=8.5, color="#c8d6de")
                y -= 0.016
            y -= 0.015
        pdf.savefig(fig)
        plt.close(fig)


def _forecast_report(job_id: str) -> dict[str, Any]:
    cfg = get_config()
    mgr = forecast_service.get_job_manager()
    job = mgr.get(job_id)
    if job is None or job.get("type") != "forecast":
        raise KeyError(f"Forecast job '{job_id}' not found")
    if job["status"] != "succeeded":
        raise RuntimeError(f"Job '{job_id}' is not complete (status={job['status']})")
    result = job.get("result") or {}
    preds_path = Path(result["output_file"])
    preds = pl.read_parquet(preds_path)

    sections: list[tuple[str, list[str]]] = [
        ("Forecast Summary", [
            f"Model: {result.get('model_name')} ({result.get('model')})",
            f"Protocol: {result.get('protocol')} — {result.get('protocol_note')}",
            f"Window: {result.get('start')} → {result.get('end')}",
            f"Feeders: {result.get('n_feeders')} | Rows: {result.get('n_rows'):,}",
            f"Total predicted: {result['summary']['total_predicted_kwh']:,.2f} kWh",
            f"Mean per interval: {result['summary']['mean_pred_kwh']:.4f} kWh",
            f"Peak interval prediction: {result['summary']['peak_pred_kwh']:.4f} kWh",
        ]),
        ("Feeders", [f"{r['METER_CODE']}: {r['total_kwh']:,.1f} kWh total, peak {r['peak_kwh']:.3f}" for r in result["summary"]["per_feeder"][:30]]),
        ("Warnings", result.get("warnings", []) or ["None"]),
        ("Confidentiality", [
            "This report contains model predictions only; no raw training records are included.",
            "October 2026 is a test-key period: predictions are not accuracy measurements.",
        ]),
    ]
    return {"job": job, "preds": preds, "sections": sections}


def _evaluation_report() -> dict[str, Any]:
    ev = catalog_service.evaluation_summary()
    sections: list[tuple[str, list[str]]] = []
    if ev["baselines"]:
        sections.append(("Phase 2 Baseline Validation", [
            f"{r['model']} | {r['split']} | WAPE={r['wape']:.4f} MAE={r['mae']:.4f} RMSE={r['rmse']:.4f} bias={r['bias']:+.4f}"
            for r in ev["baselines"]
        ]))
    sep_models = ev["phase5"].get("val_sep_models") or []
    if sep_models:
        sections.append(("Phase 5 val_sep Models", [
            f"{r['model']} | WAPE={r['wape']:.4f} MAE={r['mae']:.4f} RMSE={r['rmse']:.4f} peakWAPE={r.get('peak_wape')}"
            for r in sep_models
        ]))
    if not sections:
        sections.append(("Evaluation", ["No evaluation reports found. Run Phase 2/4/5 scripts to generate verified metrics."]))
    ens = ev["phase5"].get("full_val_sep_oof_ensemble")
    if ens:
        sections.append(("OOF Ensemble (val_sep)", [f"WAPE={ens.get('wape')} MAE={ens.get('mae')} RMSE={ens.get('rmse')} bias={ens.get('bias')}"]))
    return {"evaluation": ev, "sections": sections}


def generate_report(kind: str, job_id: str | None = None) -> dict[str, Any]:
    """Generate a report bundle under outputs/reports/api/<id>/."""
    if kind == "forecast_summary":
        if not job_id:
            raise ValueError("job_id is required for forecast_summary reports")
        bundle = _forecast_report(job_id)
        sections = bundle["sections"]
        preds = bundle["preds"]
        csv_rows: pl.DataFrame | None = preds
    elif kind == "evaluation_summary":
        bundle = _evaluation_report()
        sections = bundle["sections"]
        csv_rows = None
        ev = bundle["evaluation"]
        flat = []
        for r in ev.get("baselines", []):
            flat.append({"source": "phase2", **{k: r.get(k) for k in ("model", "split", "wape", "mae", "rmse", "bias", "n_rows")}})
        for r in ev["phase5"].get("val_sep_models", []):
            flat.append({"source": "phase5", **{k: r.get(k) for k in ("model", "split", "wape", "mae", "rmse", "bias", "n_rows")}})
        csv_rows = pl.DataFrame(flat) if flat else None
    elif kind == "system_snapshot":
        status = system_service.system_status()
        diag = system_service.diagnostics()
        sections = [
            ("System Status", [f"{k}: {v}" for k, v in status.items() if not isinstance(v, (dict, list))]),
            ("Datasets", [f"datasets_ready={status['datasets_ready']} test_keys_match={status['test_keys_match_expected']}"]),
            ("Import Failures", [f"{p['package']}: {p['import_error']}" for p in diag["import_failures"]] or ["None"]),
        ]
        csv_rows = None
    else:
        raise ValueError(f"Unknown report kind '{kind}'. Supported: forecast_summary, evaluation_summary, system_snapshot")

    report_id = f"{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid_short()}"
    out_dir = ensure_dir(_reports_root() / report_id)
    manifest: dict[str, Any] = {
        "id": report_id,
        "kind": kind,
        "created_at": datetime.now().isoformat(sep=" "),
        "job_id": job_id,
        "files": [],
    }

    json_path = out_dir / "report.json"
    json_path.write_text(
        json.dumps({"manifest": manifest, "sections": [{"heading": h, "lines": l} for h, l in sections]}, indent=2, default=str),
        encoding="utf-8",
    )
    manifest["files"].append(json_path.name)

    if csv_rows is not None and csv_rows.height:
        csv_path = out_dir / "data.csv"
        csv_rows.write_csv(csv_path)
        manifest["files"].append(csv_path.name)

    pdf_path = out_dir / "report.pdf"
    title = f"GridPulse AI — {kind.replace('_', ' ').title()}"
    _write_pdf(pdf_path, title, sections)
    manifest["files"].append(pdf_path.name)

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def uuid_short() -> str:
    import uuid

    return uuid.uuid4().hex[:6]


def list_reports() -> list[dict[str, Any]]:
    root = _reports_root()
    out: list[dict[str, Any]] = []
    if root.exists():
        for d in sorted(root.iterdir(), reverse=True):
            if d.is_dir():
                try:
                    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
                    out.append(manifest)
                except Exception:  # noqa: BLE001
                    continue
    return out[:100]


def report_file_path(report_id: str, filename: str) -> Path:
    if not _SAFE_NAME.match(report_id) or not _SAFE_NAME.match(filename):
        raise ValueError("Invalid report id or filename")
    path = (_reports_root() / report_id / filename).resolve()
    root = _reports_root().resolve()
    if root not in path.parents:
        raise ValueError("Path escapes report directory")
    if not path.exists():
        raise FileNotFoundError(path)
    return path
