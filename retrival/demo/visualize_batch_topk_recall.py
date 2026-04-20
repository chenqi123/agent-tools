from __future__ import annotations

import argparse
import ast
import html
import json

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import TREE_BUILDER_SKILLS_DIR


LINE_RE = re.compile(
    r"\[query\s+(?P<index>\d+)/(?:\d+)\]\s+"
    r"hit=(?P<hit>True|False)\s+"
    r"recall@(?P<k>\d+)=(?P<recall>[0-9.]+)\s+"
    r"(?:baseline@\d+=[0-9.]+\s+)?"
    r"skill=(?P<skill>.+?)\s+"
    r"query=(?P<query>.+?)\s+"
    r"target=(?P<target>\[.*?\])\s+"
    r"pred=(?P<pred>\[.*?\])"
    r"(?:\s+baseline_pred=(?P<baseline_pred>\[.*?\]))?"
    r"\s+attempts=(?P<attempts>\d+)\s+error=(?P<error>.*)$"
)


@dataclass
class QueryRecord:
    index: int
    skill_name: str
    query: str
    target_cids: List[str]
    predicted_cids: List[str]
    hit: bool
    attempts: int
    error: str


def _literal_list(text: str) -> List[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    try:
        parsed = ast.literal_eval(raw)
    except Exception:
        return []
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return []


def _parse_log(path: Path) -> Tuple[List[QueryRecord], List[QueryRecord], str]:
    records: List[QueryRecord] = []
    baseline_records: List[QueryRecord] = []
    baseline_model = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        match = LINE_RE.search(line)
        if not match:
            continue
        index = int(match.group("index"))
        skill_name = str(match.group("skill")).strip()
        query = str(match.group("query")).strip()
        target_cids = _literal_list(match.group("target"))
        predicted_cids = _literal_list(match.group("pred"))
        hit = str(match.group("hit")) == "True"
        attempts = int(match.group("attempts"))
        error = str(match.group("error") or "").strip()
        records.append(
            QueryRecord(
                index=index,
                skill_name=skill_name,
                query=query,
                target_cids=target_cids,
                predicted_cids=predicted_cids,
                hit=hit,
                attempts=attempts,
                error=error,
            )
        )
        baseline_pred = _literal_list(match.group("baseline_pred"))
        if baseline_pred:
            baseline_hit = bool(set(baseline_pred) & set(target_cids))
            baseline_records.append(
                QueryRecord(
                    index=index,
                    skill_name=skill_name,
                    query=query,
                    target_cids=target_cids,
                    predicted_cids=baseline_pred,
                    hit=baseline_hit,
                    attempts=1,
                    error="",
                )
            )
    return records, baseline_records, baseline_model


def _parse_report_json(path: Path) -> Tuple[List[QueryRecord], List[QueryRecord], str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    details = payload.get("details", []) if isinstance(payload, dict) else []
    baseline_payload = payload.get("embedding_baseline", {}) if isinstance(payload, dict) else {}
    baseline_details = baseline_payload.get("details", []) if isinstance(baseline_payload, dict) else []
    baseline_model = str(baseline_payload.get("model") or "").strip() if isinstance(baseline_payload, dict) else ""

    records: List[QueryRecord] = []
    for idx, item in enumerate(details, start=1):
        if not isinstance(item, dict):
            continue
        records.append(
            QueryRecord(
                index=idx,
                skill_name=str(item.get("skill_name") or "").strip(),
                query=str(item.get("query") or "").strip(),
                target_cids=[str(v) for v in item.get("target_cids", []) if str(v).strip()],
                predicted_cids=[str(v) for v in item.get("predicted_cids_top_k", []) if str(v).strip()],
                hit=bool(item.get("hit")),
                attempts=int(item.get("invoke_attempts") or 0),
                error=str(item.get("invoke_error") or "").strip(),
            )
        )

    baseline_records: List[QueryRecord] = []
    for idx, item in enumerate(baseline_details, start=1):
        if not isinstance(item, dict):
            continue
        baseline_records.append(
            QueryRecord(
                index=idx,
                skill_name=str(item.get("skill_name") or "").strip(),
                query=str(item.get("query") or "").strip(),
                target_cids=[str(v) for v in item.get("target_cids", []) if str(v).strip()],
                predicted_cids=[str(v) for v in item.get("predicted_cids_top_k", []) if str(v).strip()],
                hit=bool(item.get("hit")),
                attempts=1,
                error=str(item.get("error") or "").strip(),
            )
        )
    return records, baseline_records, baseline_model


def load_records(path: Path) -> Tuple[List[QueryRecord], List[QueryRecord], str]:
    if path.suffix.lower() == ".json":
        return _parse_report_json(path)
    return _parse_log(path)


def summarize_by_skill(records: Iterable[QueryRecord]) -> List[Dict[str, Any]]:
    buckets: Dict[str, Dict[str, Any]] = {}
    for record in records:
        bucket = buckets.setdefault(
            record.skill_name,
            {
                "skill_name": record.skill_name,
                "total": 0,
                "hits": 0,
                "errors": 0,
                "queries": [],
            },
        )
        bucket["total"] += 1
        if record.hit:
            bucket["hits"] += 1
        if record.error:
            bucket["errors"] += 1
        bucket["queries"].append(
            {
                "query": record.query,
                "hit": record.hit,
                "target_cids": list(record.target_cids),
                "predicted_cids": list(record.predicted_cids),
                "attempts": record.attempts,
                "error": record.error,
            }
        )
    rows: List[Dict[str, Any]] = []
    for bucket in buckets.values():
        total = int(bucket["total"])
        hits = int(bucket["hits"])
        bucket["hit_rate"] = (hits / total) if total else 0.0
        rows.append(bucket)
    rows.sort(key=lambda item: (-float(item["hit_rate"]), str(item["skill_name"])))
    return rows


def merge_comparison_rows(
    primary_rows: List[Dict[str, Any]],
    baseline_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    primary_map = {str(row["skill_name"]): row for row in primary_rows}
    baseline_map = {str(row["skill_name"]): row for row in baseline_rows}
    skills = sorted(set(primary_map) | set(baseline_map))
    merged: List[Dict[str, Any]] = []
    for skill in skills:
        primary = primary_map.get(skill, {"skill_name": skill, "total": 0, "hits": 0, "hit_rate": 0.0, "errors": 0, "queries": []})
        baseline = baseline_map.get(skill, {"skill_name": skill, "total": 0, "hits": 0, "hit_rate": 0.0, "errors": 0, "queries": []})
        merged.append(
            {
                "skill_name": skill,
                "primary_hits": int(primary["hits"]),
                "primary_total": int(primary["total"]),
                "primary_rate": float(primary["hit_rate"]),
                "primary_errors": int(primary.get("errors", 0)),
                "baseline_hits": int(baseline["hits"]),
                "baseline_total": int(baseline["total"]),
                "baseline_rate": float(baseline["hit_rate"]),
                "baseline_errors": int(baseline.get("errors", 0)),
                "delta": float(primary["hit_rate"]) - float(baseline["hit_rate"]),
            }
        )
    merged.sort(key=lambda item: (-item["primary_rate"], str(item["skill_name"])))
    return merged


def _overall_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = sum(int(row["total"]) for row in rows)
    hits = sum(int(row["hits"]) for row in rows)
    return {
        "skills": len(rows),
        "total_queries": total,
        "hits": hits,
        "hit_rate": (hits / total) if total else 0.0,
    }


def _bar_svg(rate: float, *, width: int = 220, height: int = 14, color: str = "#1d4ed8") -> str:
    safe_rate = max(0.0, min(1.0, float(rate)))
    fill = round(width * safe_rate, 2)
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        f'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="7" fill="#e5e7eb"/>'
        f'<rect x="0" y="0" width="{fill}" height="{height}" rx="7" fill="{color}"/>'
        "</svg>"
    )


def build_html(
    primary_rows: List[Dict[str, Any]],
    baseline_rows: List[Dict[str, Any]],
    source_path: Path,
    baseline_model: str,
) -> str:
    overall = _overall_summary(primary_rows)
    baseline_overall = _overall_summary(baseline_rows) if baseline_rows else None
    comparison_rows = merge_comparison_rows(primary_rows, baseline_rows) if baseline_rows else []

    primary_map = {str(row["skill_name"]): row for row in primary_rows}
    baseline_map = {str(row["skill_name"]): row for row in baseline_rows}

    detail_sections: List[str] = []
    for skill_name in sorted(set(primary_map) | set(baseline_map)):
        primary = primary_map.get(skill_name, {"hits": 0, "total": 0, "hit_rate": 0.0, "queries": []})
        baseline = baseline_map.get(skill_name, {"hits": 0, "total": 0, "hit_rate": 0.0, "queries": []})
        baseline_query_map = {str(item["query"]): item for item in baseline.get("queries", [])}
        query_rows = []
        for item in primary.get("queries", []):
            baseline_item = baseline_query_map.get(str(item["query"]), {})
            query_rows.append(
                "<tr>"
                f"<td>{html.escape(str(item['query']))}</td>"
                f"<td>{'HIT' if item['hit'] else 'MISS'}</td>"
                f"<td>{'HIT' if baseline_item.get('hit') else 'MISS' if baseline_item else '(none)'}</td>"
                f"<td>{html.escape(', '.join(item['target_cids']) or '(none)')}</td>"
                f"<td>{html.escape(', '.join(item['predicted_cids']) or '(none)')}</td>"
                f"<td>{html.escape(', '.join(baseline_item.get('predicted_cids', [])) or '(none)')}</td>"
                f"<td>{int(item['attempts'])}</td>"
                f"<td>{html.escape(str(item['error']) or '')}</td>"
                "</tr>"
            )
        detail_sections.append(
            "<section class='card'>"
            f"<h3>{html.escape(str(skill_name))}</h3>"
            f"<p>Orchestrator: {int(primary.get('hits', 0))}/{int(primary.get('total', 0))} = {float(primary.get('hit_rate', 0.0)) * 100:.2f}%"
            + (
                f" | Embedding baseline: {int(baseline.get('hits', 0))}/{int(baseline.get('total', 0))} = {float(baseline.get('hit_rate', 0.0)) * 100:.2f}%"
                if baseline_rows
                else ""
            )
            + "</p>"
            "<table><thead><tr><th>Query</th><th>Orchestrator</th><th>Baseline</th><th>Target</th><th>Predicted</th><th>Baseline Predicted</th><th>Attempts</th><th>Error</th></tr></thead>"
            f"<tbody>{''.join(query_rows)}</tbody></table>"
            "</section>"
        )

    summary_rows = []
    for row in primary_rows:
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(str(row['skill_name']))}</td>"
            f"<td>{int(row['hits'])}</td>"
            f"<td>{int(row['total'])}</td>"
            f"<td>{float(row['hit_rate']) * 100:.2f}%</td>"
            f"<td>{_bar_svg(float(row['hit_rate']), color='#1d4ed8')}</td>"
            f"<td>{int(row['errors'])}</td>"
            "</tr>"
        )

    baseline_summary_rows = []
    for row in baseline_rows:
        baseline_summary_rows.append(
            "<tr>"
            f"<td>{html.escape(str(row['skill_name']))}</td>"
            f"<td>{int(row['hits'])}</td>"
            f"<td>{int(row['total'])}</td>"
            f"<td>{float(row['hit_rate']) * 100:.2f}%</td>"
            f"<td>{_bar_svg(float(row['hit_rate']), color='#059669')}</td>"
            f"<td>{int(row['errors'])}</td>"
            "</tr>"
        )

    comparison_table = ""
    if comparison_rows:
        rows_html = []
        for row in comparison_rows:
            delta = float(row["delta"]) * 100
            delta_text = f"{delta:+.2f}%"
            rows_html.append(
                "<tr>"
                f"<td>{html.escape(str(row['skill_name']))}</td>"
                f"<td>{row['primary_hits']}/{row['primary_total']}</td>"
                f"<td>{row['primary_rate'] * 100:.2f}%</td>"
                f"<td>{row['baseline_hits']}/{row['baseline_total']}</td>"
                f"<td>{row['baseline_rate'] * 100:.2f}%</td>"
                f"<td>{delta_text}</td>"
                "</tr>"
            )
        comparison_table = (
            "<section class='card' style='margin-top: 24px;'>"
            "<h3>Orchestrator vs Embedding Baseline</h3>"
            "<table><thead><tr><th>Skill</th><th>Orchestrator</th><th>Orchestrator Rate</th><th>Baseline</th><th>Baseline Rate</th><th>Delta</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
            "</section>"
        )

    baseline_block = ""
    if baseline_rows:
        baseline_block = (
            "<section class='card' style='margin-top: 24px;'>"
            f"<h3>Embedding Baseline Summary{(' (' + html.escape(baseline_model) + ')') if baseline_model else ''}</h3>"
            "<table><thead><tr><th>Skill</th><th>Hits</th><th>Total</th><th>Hit Rate</th><th>Bar</th><th>Errors</th></tr></thead>"
            f"<tbody>{''.join(baseline_summary_rows)}</tbody></table>"
            "</section>"
        )

    baseline_metrics = ""
    if baseline_overall is not None:
        baseline_metrics = (
            f"<div class='metric'><span class='muted'>Baseline Hits</span><strong>{baseline_overall['hits']}</strong></div>"
            f"<div class='metric'><span class='muted'>Baseline Hit Rate</span><strong>{baseline_overall['hit_rate'] * 100:.2f}%</strong></div>"
        )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Batch Top-K Recall Visualization</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --line: #dbe4f0;
      --text: #0f172a;
      --muted: #475569;
      --accent: #1d4ed8;
      --accent2: #059669;
    }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background: linear-gradient(180deg, #eef4ff 0%, var(--bg) 45%);
    }}
    .wrap {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }}
    .hero {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: 24px;
      box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06);
    }}
    .hero h1, .card h3 {{ margin: 0 0 12px; }}
    .muted {{ color: var(--muted); }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-top: 20px;
    }}
    .metric, .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 18px;
    }}
    .metric strong {{
      display: block;
      font-size: 28px;
      margin-top: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 16px;
      background: var(--card);
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 10px 12px;
      text-align: left;
      vertical-align: top;
      font-size: 14px;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
    }}
    .sections {{
      display: grid;
      gap: 18px;
      margin-top: 24px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>Batch Top-K Recall Visualization</h1>
      <p class="muted">Source: {html.escape(str(source_path))}</p>
      <div class="grid">
        <div class="metric"><span class="muted">Skills</span><strong>{overall['skills']}</strong></div>
        <div class="metric"><span class="muted">Total Queries</span><strong>{overall['total_queries']}</strong></div>
        <div class="metric"><span class="muted">Orchestrator Hits</span><strong>{overall['hits']}</strong></div>
        <div class="metric"><span class="muted">Orchestrator Hit Rate</span><strong>{overall['hit_rate'] * 100:.2f}%</strong></div>
        {baseline_metrics}
      </div>
    </div>

    <section class="card" style="margin-top: 24px;">
      <h3>Orchestrator Summary</h3>
      <table>
        <thead>
          <tr><th>Skill</th><th>Hits</th><th>Total</th><th>Hit Rate</th><th>Bar</th><th>Errors</th></tr>
        </thead>
        <tbody>
          {''.join(summary_rows)}
        </tbody>
      </table>
    </section>

    {baseline_block}
    {comparison_table}

    <div class="sections">
      {''.join(detail_sections)}
    </div>
  </div>
</body>
</html>"""


def _slugify_skill_name(value: str) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    text = re.sub(r"-{2,}", "-", text)
    return text.strip("-")


def _read_skill_markdown(skill_dir: Path) -> str:
    for filename in ("SKILL.md", "skill.md", "Skill.md"):
        path = skill_dir / filename
        if path.exists():
            return path.read_text(encoding="utf-8")
    return ""


def load_skill_contents(skill_names: Iterable[str], skills_root: Path) -> Dict[str, str]:
    skill_names_list = [str(name).strip() for name in skill_names if str(name).strip()]
    unique_names = sorted(set(skill_names_list))
    if not skills_root.exists():
        return {name: "" for name in unique_names}

    direct_map = {item.name: item for item in skills_root.iterdir() if item.is_dir()}
    slug_map = {_slugify_skill_name(item.name): item for item in skills_root.iterdir() if item.is_dir()}
    contents: Dict[str, str] = {}
    for skill_name in unique_names:
        skill_dir = direct_map.get(skill_name)
        if skill_dir is None:
            skill_dir = slug_map.get(_slugify_skill_name(skill_name))
        contents[skill_name] = _read_skill_markdown(skill_dir) if skill_dir is not None else ""
    return contents


def build_presentation_html(
    primary_rows: List[Dict[str, Any]],
    source_path: Path,
    skill_contents: Dict[str, str],
) -> str:
    overall = _overall_summary(primary_rows)
    summary_rows = []
    detail_sections = []
    for index, row in enumerate(primary_rows, start=1):
        skill_name = str(row["skill_name"])
        anchor = f"skill-{index}"
        skill_content = str(skill_contents.get(skill_name) or "").strip()
        summary_rows.append(
            "<tr>"
            f"<td><a href='#{anchor}'>{html.escape(skill_name)}</a></td>"
            f"<td>{int(row['hits'])}</td>"
            f"<td>{int(row['total'])}</td>"
            f"<td>{float(row['hit_rate']) * 100:.2f}%</td>"
            f"<td>{_bar_svg(float(row['hit_rate']), color='#1d4ed8')}</td>"
            "</tr>"
        )
        query_rows = []
        for item in row.get("queries", []):
            query_rows.append(
                "<tr>"
                f"<td>{html.escape(str(item['query']))}</td>"
                f"<td>{'HIT' if item['hit'] else 'MISS'}</td>"
                f"<td>{html.escape(', '.join(item['target_cids']) or '(none)')}</td>"
                f"<td>{html.escape(', '.join(item['predicted_cids']) or '(none)')}</td>"
                f"<td>{int(item['attempts'])}</td>"
                f"<td>{html.escape(str(item['error']) or '')}</td>"
                "</tr>"
            )
        detail_sections.append(
            "<section class='card skill-card'>"
            f"<h3 id='{anchor}'>{html.escape(skill_name)}</h3>"
            f"<p class='muted'>Hit Rate: {float(row['hit_rate']) * 100:.2f}% ({int(row['hits'])}/{int(row['total'])})</p>"
            "<details class='skill-content' open>"
            "<summary>Skill Content</summary>"
            f"<pre>{html.escape(skill_content or 'SKILL.md not found.')}</pre>"
            "</details>"
            "<table><thead><tr><th>Query</th><th>Result</th><th>Target</th><th>Predicted</th><th>Attempts</th><th>Error</th></tr></thead>"
            f"<tbody>{''.join(query_rows)}</tbody></table>"
            "</section>"
        )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Batch Top-K Recall Showcase</title>
  <style>
    :root {{
      --bg: #f6f8fc;
      --card: #ffffff;
      --line: #d8e1ee;
      --text: #10203a;
      --muted: #56657f;
      --accent: #1d4ed8;
    }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--text);
      background:
        radial-gradient(circle at top left, rgba(29, 78, 216, 0.10), transparent 32%),
        linear-gradient(180deg, #f3f7ff 0%, var(--bg) 48%);
    }}
    .wrap {{
      max-width: 1280px;
      margin: 0 auto;
      padding: 32px 20px 48px;
    }}
    .hero, .card {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 20px;
      box-shadow: 0 14px 34px rgba(15, 23, 42, 0.06);
    }}
    .hero {{
      padding: 28px;
    }}
    .hero h1, .card h3 {{
      margin: 0 0 12px;
    }}
    .muted {{
      color: var(--muted);
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-top: 20px;
    }}
    .metric {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 18px;
    }}
    .metric strong {{
      display: block;
      font-size: 28px;
      margin-top: 8px;
    }}
    .sections {{
      display: grid;
      gap: 18px;
      margin-top: 24px;
    }}
    .card {{
      padding: 20px;
    }}
    .skill-card {{
      scroll-margin-top: 24px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 16px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 10px 12px;
      text-align: left;
      vertical-align: top;
      font-size: 14px;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
    }}
    a {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
    }}
    a:hover {{
      text-decoration: underline;
    }}
    details.skill-content {{
      margin-top: 16px;
      border: 1px solid var(--line);
      border-radius: 14px;
      overflow: hidden;
      background: #fbfdff;
    }}
    details.skill-content summary {{
      cursor: pointer;
      list-style: none;
      padding: 14px 16px;
      font-weight: 600;
      color: var(--accent);
      background: rgba(29, 78, 216, 0.05);
    }}
    details.skill-content pre {{
      margin: 0;
      padding: 16px;
      overflow: auto;
      white-space: pre-wrap;
      word-break: break-word;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 13px;
      line-height: 1.5;
      background: #fbfdff;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <h1>Batch Top-K Recall Showcase</h1>
      <p class="muted">Source: {html.escape(str(source_path))}</p>
      <div class="grid">
        <div class="metric"><span class="muted">Total Queries</span><strong>{overall['total_queries']}</strong></div>
        <div class="metric"><span class="muted">Orchestrator Hits</span><strong>{overall['hits']}</strong></div>
        <div class="metric"><span class="muted">Orchestrator Hit Rate</span><strong>{overall['hit_rate'] * 100:.2f}%</strong></div>
      </div>
    </div>

    <section class="card" style="margin-top: 24px;">
      <h3>Skill Overview</h3>
      <table>
        <thead>
          <tr><th>Skill</th><th>Hits</th><th>Total</th><th>Hit Rate</th><th>Bar</th></tr>
        </thead>
        <tbody>
          {''.join(summary_rows)}
        </tbody>
      </table>
    </section>

    <div class="sections">
      {''.join(detail_sections)}
    </div>
  </div>
</body>
</html>"""


def print_skill_summary(rows: List[Dict[str, Any]], *, title: str) -> None:
    print(f"\n{title}")
    if not rows:
        print("No query rows parsed.")
        return
    skill_width = max(len("skill"), max(len(str(row["skill_name"])) for row in rows))
    print(f"{'skill'.ljust(skill_width)}  hits  total  hit_rate")
    print(f"{'-' * skill_width}  ----  -----  --------")
    for row in rows:
        print(
            f"{str(row['skill_name']).ljust(skill_width)}  "
            f"{int(row['hits']):>4}  "
            f"{int(row['total']):>5}  "
            f"{float(row['hit_rate']) * 100:>7.2f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse batch_topk_recall logs and visualize per-skill hit rates.")
    parser.add_argument("--input", required=True, help="Path to batch_topk_recall .log or report .json")
    parser.add_argument(
        "--html-output",
        default="orchestrator/output/batch_topk_recall_visualization.html",
        help="Path to output HTML visualization",
    )
    parser.add_argument(
        "--presentation-html-output",
        default="orchestrator/output/batch_topk_recall_presentation.html",
        help="Path to output presentation HTML without baseline blocks",
    )
    parser.add_argument(
        "--skills-root",
        default=str(TREE_BUILDER_SKILLS_DIR),
        help="Directory containing per-skill SKILL.md folders",
    )
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    html_output_path = Path(args.html_output).expanduser().resolve()
    presentation_html_output_path = Path(args.presentation_html_output).expanduser().resolve()
    skills_root = Path(args.skills_root).expanduser().resolve()
    primary_records, baseline_records, baseline_model = load_records(input_path)
    primary_rows = summarize_by_skill(primary_records)
    baseline_rows = summarize_by_skill(baseline_records)
    skill_contents = load_skill_contents((row["skill_name"] for row in primary_rows), skills_root)

    print_skill_summary(primary_rows, title="Orchestrator")
    if baseline_rows:
        print_skill_summary(baseline_rows, title=f"Embedding Baseline{(' (' + baseline_model + ')') if baseline_model else ''}")

    html_output_path.parent.mkdir(parents=True, exist_ok=True)
    html_output_path.write_text(build_html(primary_rows, baseline_rows, input_path, baseline_model), encoding="utf-8")
    presentation_html_output_path.parent.mkdir(parents=True, exist_ok=True)
    presentation_html_output_path.write_text(
        build_presentation_html(primary_rows, input_path, skill_contents),
        encoding="utf-8",
    )
    print(f"\nHTML saved to {html_output_path}")
    print(f"Presentation HTML saved to {presentation_html_output_path}")


if __name__ == "__main__":
    main()
