"""
HTML dashboard generator for offline document ingestion runs.
"""

from pathlib import Path
from ..schemas import IngestionRunRecord


def export_ingestion_html(record: IngestionRunRecord, output_path: Path) -> Path:
    """
    Generates a standalone HTML dashboard report for an ingestion run.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    status_colors = {
        "SUCCESS": "#10b981",
        "PARTIAL": "#f59e0b",
        "FAILED": "#ef4444",
        "ROLLED_BACK": "#f97316",
    }
    badge_color = status_colors.get(record.status, "#6b7280")

    phase_rows = "".join(
        f"<tr><td><strong>{p.phase_name.replace('_', ' ').title()}</strong></td>"
        f"<td>{p.duration_ms:,.1f} ms</td><td>{p.input_count}</td><td>{p.output_count}</td>"
        f"<td>{p.retries}</td><td><span class='badge' style='background:{status_colors.get(p.status, '#6b7280')}'>{p.status}</span></td></tr>"
        for p in record.phases.values()
    )

    integrity_rows = "".join(
        f"<tr><td>{c.check_name.replace('_', ' ').title()}</td>"
        f"<td><span class='badge' style='background:{'#10b981' if c.passed else '#ef4444'}'>{'PASS' if c.passed else 'FAIL'}</span></td>"
        f"<td>{c.message}</td></tr>"
        for c in record.integrity_checks
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Ingestion Report: {record.ingestion_run_id}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 2rem; background: #0f172a; color: #f8fafc; }}
    .card {{ background: #1e293b; border-radius: 0.75rem; padding: 1.5rem; margin-bottom: 1.5rem; border: 1px solid #334155; }}
    h1, h2, h3 {{ color: #e2e8f0; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; }}
    th, td {{ text-align: left; padding: 0.75rem; border-bottom: 1px solid #334155; }}
    th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
    .badge {{ padding: 0.25rem 0.6rem; border-radius: 9999px; font-size: 0.8rem; font-weight: bold; color: white; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Ingestion Run: {record.ingestion_run_id}</h1>
    <p>Status: <span class="badge" style="background:{badge_color}">{record.status}</span> | Tenant: <code>{record.tenant_id}</code> | Document: <code>{record.doc_id}</code> (Version: <code>{record.version_id}</code>)</p>
    <p>Source: <code>{record.original_filename}</code> | SHA-256: <code>{record.source_hash}</code> | Total Time: {record.total_duration_ms:,.1f} ms</p>
  </div>

  <div class="card">
    <h2>Phase Execution Summary</h2>
    <table>
      <thead><tr><th>Phase</th><th>Duration</th><th>Input</th><th>Output</th><th>Retries</th><th>Status</th></tr></thead>
      <tbody>{phase_rows}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Deterministic Integrity Checks</h2>
    <table>
      <thead><tr><th>Check</th><th>Status</th><th>Message</th></tr></thead>
      <tbody>{integrity_rows}</tbody>
    </table>
  </div>
</body>
</html>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    return output_path
