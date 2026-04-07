"""
generate_report.py
==================
Drone Waste Surveillance — Professional Report Generator
Produces a self-contained HTML report (+ optional PDF via report_pdf.py)
from the surveillance_data.json produced by app.py.

New in this version
-------------------
  • Section 0  — Mission Analysis debrief (Qwen-generated prose, passed in from app.py)
  • Section 7  — Per-image observation cards with full detail
  • Chart.js severity timeline (no extra pip dependency)
  • Clean-frame handling: "[Clean frame]" summary shown with green styling
  • Tighter FIELD_MAP match to app.py schema (summary field now used)
  • Robust `generate()` signature: accepts optional `mission_analysis` kwarg
  • PDF: Mission Analysis cover text, severity timeline bar chart

Usage (standalone):
    python generate_report.py --input surveillance_data.json
    python generate_report.py --input data.json --out report.html --title "KGP Survey"

Called from app.py:
    from generate_report import generate as _generate_report
    _generate_report(input_path=DATASET_FILE, output_path=report_path,
                     make_pdf=True, mission_analysis="Analyst debrief text...")

Requirements:
    pip install folium jinja2
    pip install fpdf2 matplotlib        # for PDF
"""

import json
import argparse
import math
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict

try:
    import folium
except ImportError:
    raise SystemExit("Run: pip install folium jinja2")

from jinja2 import Template


# ══════════════════════════════════════════════════════════════════════════════
#  SCHEMA CONFIG  — matches app.py surveillance_data.json exactly
# ══════════════════════════════════════════════════════════════════════════════

FIELD_MAP = {
    "id":        "image_id",
    "timestamp": "timestamp",
    "location":  "location",      # [lat, lon] list
    "lat":       None,
    "lon":       None,
    "objects":   "objects_detected",
    "caption":   "caption",
    "summary":   "summary",       # NEW — Qwen-generated per-image summary
    "severity":  "severity_score",
    "emergency": "Emergency situation",
}

SEVERITY_BANDS = [
    (0,  0,  "Clean",    "#2e7d32", "#e8f5e9"),
    (1,  3,  "Low",      "#388e3c", "#f1f8e9"),
    (4,  6,  "Medium",   "#f57c00", "#fff8e1"),
    (7,  9,  "High",     "#d32f2f", "#ffebee"),
    (10, 99, "Critical", "#6a0000", "#fce4ec"),
]

TS_FORMATS = [
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
    "%Y/%m/%d %H:%M:%S", "%d-%m-%Y %H:%M:%S",
    "%d/%m/%Y %H:%M:%S", "%Y-%m-%d",
]

DEFAULT_TITLE    = "Drone Waste Surveillance Report"
DEFAULT_SUBTITLE = "Automated Area Monitoring — IIT Kharagpur Waste Management Analysis"
HOTSPOT_RADIUS_KM = 0.40


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get(rec, key, default=None):
    k = FIELD_MAP.get(key)
    return rec.get(k, default) if k else default


def fmt_label(s):
    return str(s).replace("_", " ").replace("-", " ").title().strip()


def parse_ts(s):
    for f in TS_FORMATS:
        try:
            return datetime.strptime(str(s).strip(), f)
        except Exception:
            pass
    return None


def classify(score, emergency):
    if emergency:
        return {"label": "Emergency", "color": "#b71c1c", "bg": "#ffebee", "text": "EMERGENCY"}
    try:
        score = int(score)
    except Exception:
        score = 0
    for lo, hi, lbl, col, bg in SEVERITY_BANDS:
        if lo <= score <= hi:
            return {"label": lbl, "color": col, "bg": bg, "text": lbl.upper()}
    return {"label": "Unknown", "color": "#757575", "bg": "#f5f5f5", "text": "UNKNOWN"}


def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    d1 = math.radians(lat2 - lat1)
    d2 = math.radians(lon2 - lon1)
    a = math.sin(d1/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d2/2)**2
    return R * 2 * math.asin(math.sqrt(a))


# ══════════════════════════════════════════════════════════════════════════════
#  DATA ENRICHMENT
# ══════════════════════════════════════════════════════════════════════════════

def extract_coords(rec):
    loc = get(rec, "location")
    if isinstance(loc, (list, tuple)) and len(loc) >= 2:
        try:
            return float(loc[0]), float(loc[1])
        except (ValueError, TypeError):
            pass
    lat, lon = get(rec, "lat"), get(rec, "lon")
    if lat is not None and lon is not None:
        try:
            return float(lat), float(lon)
        except (ValueError, TypeError):
            pass
    return None, None


_HAZARD_WORDS = frozenset({
    "garbage", "waste", "trash", "litter", "debris", "rubbish",
    "dump", "plastic", "sewage", "pollut", "landfill", "refuse",
    "chemical", "spill", "toxic", "fire", "flood", "rubble",
    "abandoned", "scrap", "contamina", "effluent",
})


def _caption_has_hazard(text):
    lower = str(text).lower()
    return any(kw in lower for kw in _HAZARD_WORDS)


def enrich(records):
    out = []
    for r in records:
        e = dict(r)
        e["_id"]      = get(r, "id", "N/A")
        e["_caption"] = get(r, "caption", "—")
        e["_summary"] = get(r, "summary", "")
        e["_score"]   = int(get(r, "severity", 0) or 0)

        # Detect clean frames — two methods:
        # Method 1: explicit marker written by app.py safety layer
        summary_raw = e["_summary"] or ""
        has_marker  = summary_raw.startswith("[Clean frame]")

        # Method 2: score==1 AND caption contains no hazard keyword
        # (catches records written before the [Clean frame] marker was added)
        score_is_clean   = e["_score"] <= 1
        caption_is_clean = not _caption_has_hazard(e["_caption"])
        inferred_clean   = score_is_clean and caption_is_clean

        e["_is_clean_frame"] = has_marker or inferred_clean
        e["_summary_clean"]  = summary_raw.replace("[Clean frame]", "").strip()

        em = get(r, "emergency", 0)
        e["_emergency"] = bool(em) and em not in (0, "0", False, None)
        e["_cls"]       = classify(e["_score"], e["_emergency"])

        raw_obj = get(r, "objects", [])
        if isinstance(raw_obj, list):
            e["_objs"] = [fmt_label(o) for o in raw_obj if str(o).strip()]
        elif isinstance(raw_obj, str) and raw_obj.strip():
            e["_objs"] = [fmt_label(raw_obj)]
        else:
            e["_objs"] = []

        ts = get(r, "timestamp", "")
        dt = parse_ts(ts)
        e["_ts_fmt"] = dt.strftime("%d %b %Y, %H:%M") if dt else str(ts) or "N/A"
        e["_dt"]     = dt
        e["_day"]    = dt.strftime("%Y-%m-%d") if dt else "Unknown"
        e["_time"]   = dt.strftime("%H:%M") if dt else ""

        lat, lon = extract_coords(r)
        e["_lat"]     = lat
        e["_lon"]     = lon
        e["_has_loc"] = lat is not None and lon is not None
        e["_gmaps"]   = f"https://www.google.com/maps?q={lat},{lon}" if e["_has_loc"] else "#"

        # Clean = safety-layer override OR very low score with no objects
        e["_clean"]   = e["_is_clean_frame"] or (len(e["_objs"]) == 0 and e["_score"] <= 1)

        capped = max(0, min(e["_score"], 10))
        e["_sev_bar"] = "■" * capped + "□" * (10 - capped)
        e["_sev_pct"] = capped * 10   # for CSS width bars

        out.append(e)
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  STATS
# ══════════════════════════════════════════════════════════════════════════════

def compute_stats(records):
    total  = len(records)
    em     = [r for r in records if r["_emergency"]]
    high   = [r for r in records if r["_cls"]["label"] in ("High", "Critical") and not r["_emergency"]]
    medium = [r for r in records if r["_cls"]["label"] == "Medium"]
    clean  = [r for r in records if r["_clean"]]
    scores = [r["_score"] for r in records]

    raw_objs = []
    for r in records:
        raw_objs.extend(get(r, "objects", []) or [])
    obj_ctr = Counter(raw_objs)

    dts = [r["_dt"] for r in records if r["_dt"]]
    date_range = (
        f"{min(dts).strftime('%d %b %Y')} to {max(dts).strftime('%d %b %Y')}"
        if dts else "N/A"
    )

    # Per-day
    day_counts   = defaultdict(int)
    day_severity = defaultdict(list)
    for r in records:
        day_counts[r["_day"]] += 1
        day_severity[r["_day"]].append(r["_score"])

    daily = sorted(
        [{"day": d, "count": day_counts[d],
          "avg_sev": round(sum(day_severity[d]) / len(day_severity[d]), 1)}
         for d in day_counts],
        key=lambda x: x["day"]
    )

    # Per-hour severity for Chart.js timeline
    # (one entry per record, sorted by timestamp)
    timeline = []
    for r in sorted(records, key=lambda x: x["_dt"] or datetime.min):
        if r["_dt"]:
            timeline.append({
                "label": r["_dt"].strftime("%m-%d %H:%M"),
                "score": r["_score"],
                "id":    r["_id"],
                "color": r["_cls"]["color"],
            })

    # Distribution by severity band
    dist = {}
    for _, _, lbl, col, _ in SEVERITY_BANDS:
        dist[lbl] = {"count": 0, "color": col}
    for r in records:
        lbl = r["_cls"]["label"] if not r["_emergency"] else "High"
        if lbl in dist:
            dist[lbl]["count"] += 1
        else:
            dist["High"]["count"] += 1

    return {
        "total":            total,
        "emergency":        len(em),
        "high":             len(high),
        "medium":           len(medium),
        "clean":            len(clean),
        "clean_pct":        round(len(clean) / total * 100) if total else 0,
        "avg_sev":          round(sum(scores) / total, 1) if total else 0,
        "max_sev":          max(scores) if scores else 0,
        "min_sev":          min(scores) if scores else 0,
        "date_range":       date_range,
        "top_objs":         [(fmt_label(k), v) for k, v in obj_ctr.most_common(10)],
        "total_detections": sum(obj_ctr.values()),
        "unique_types":     len(obj_ctr),
        "daily":            daily,
        "dist":             dist,
        "timeline":         timeline,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  HOTSPOT CLUSTERING
# ══════════════════════════════════════════════════════════════════════════════

def find_clusters(records, radius_km=HOTSPOT_RADIUS_KM):
    located = [r for r in records if r["_has_loc"]]
    used, clusters = set(), []
    for i, r in enumerate(located):
        if i in used:
            continue
        grp = [i]
        for j, r2 in enumerate(located):
            if j != i and j not in used:
                if haversine(r["_lat"], r["_lon"], r2["_lat"], r2["_lon"]) <= radius_km:
                    grp.append(j)
        for g in grp:
            used.add(g)
        members  = [located[g] for g in grp]
        max_sev  = max(m["_score"] for m in members)
        has_em   = any(m["_emergency"] for m in members)
        clusters.append({
            "center_lat": round(sum(m["_lat"] for m in members) / len(members), 6),
            "center_lon": round(sum(m["_lon"] for m in members) / len(members), 6),
            "count":      len(members),
            "max_sev":    max_sev,
            "has_em":     has_em,
            "cls":        classify(max_sev, has_em),
            "ids":        [m["_id"] for m in members],
            "avg_sev":    round(sum(m["_score"] for m in members) / len(members), 1),
        })
    return sorted(clusters, key=lambda c: (-c["has_em"], -c["max_sev"]))


# ══════════════════════════════════════════════════════════════════════════════
#  MAP
# ══════════════════════════════════════════════════════════════════════════════

def build_map(records, clusters):
    located = [r for r in records if r["_has_loc"]]
    if not located:
        return "<p style='color:#666;font-style:italic;padding:20px'>No GPS location data available.</p>"

    clat = sum(r["_lat"] for r in located) / len(located)
    clon = sum(r["_lon"] for r in located) / len(located)
    m = folium.Map(location=[clat, clon], zoom_start=15, tiles="OpenStreetMap")

    # Intensity circles
    density_group = folium.FeatureGroup(name="Waste Intensity", show=True)
    for r in located:
        folium.Circle(
            location=[r["_lat"], r["_lon"]],
            radius=80 + r["_score"] * 20,
            color=r["_cls"]["color"],
            fill=True,
            fill_opacity=max(0.08, 0.05 + r["_score"] * 0.025),
            weight=0,
        ).add_to(density_group)
    density_group.add_to(m)

    # Markers
    marker_group = folium.FeatureGroup(name="Observation Points", show=True)
    for r in located:
        sev_bar  = "■" * r["_score"] + "□" * max(0, 10 - r["_score"])
        objs_str = ", ".join(r["_objs"]) if r["_objs"] else "None detected"
        em_flag  = "<b style='color:#b71c1c'>[EMERGENCY]</b><br>" if r["_emergency"] else ""
        clean_flag = "<span style='color:#2e7d32;font-size:11px'>[Clean frame]</span><br>" if r["_is_clean_frame"] else ""

        # Summary text (strip clean marker)
        summary_display = ""
        if r["_summary_clean"]:
            summary_display = f"<div style='margin-bottom:4px;font-style:italic;color:#555;font-size:12px'>{r['_summary_clean'][:120]}...</div>"

        popup_html = f"""
        <div style="font-family:'Segoe UI',Arial;min-width:240px;font-size:13px;line-height:1.7">
          <div style="font-size:13px;font-weight:700;border-bottom:1px solid #eee;
                      padding-bottom:5px;margin-bottom:8px">{r['_id']}</div>
          {em_flag}{clean_flag}
          <div style="color:{r['_cls']['color']};font-weight:600;margin-bottom:4px">
            {r['_cls']['label']} — Severity {r['_score']}/10
          </div>
          <div style="font-family:monospace;color:{r['_cls']['color']};
                      letter-spacing:2px;margin-bottom:8px">{sev_bar}</div>
          <div style="margin-bottom:4px"><b>Caption:</b> {r['_caption']}</div>
          {summary_display}
          <div style="margin-bottom:4px"><b>Timestamp:</b> {r['_ts_fmt']}</div>
          <div style="margin-bottom:4px"><b>Coordinates:</b> {r['_lat']:.6f}, {r['_lon']:.6f}</div>
          <div style="margin-bottom:8px"><b>Detected:</b> {objs_str}</div>
          <a href="{r['_gmaps']}" target="_blank"
             style="font-size:12px;color:#1565c0;text-decoration:none">
            View on Google Maps &rarr;
          </a>
        </div>"""

        folium.CircleMarker(
            location=[r["_lat"], r["_lon"]],
            radius=7 + (r["_score"] // 3),
            color=r["_cls"]["color"],
            fill=True,
            fill_color=r["_cls"]["color"],
            fill_opacity=0.85,
            weight=2,
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"{r['_id']}  |  {r['_cls']['label']}  |  Score: {r['_score']}",
        ).add_to(marker_group)
    marker_group.add_to(m)

    # Cluster rings
    cluster_group = folium.FeatureGroup(name="Hotspot Clusters", show=False)
    for c in clusters:
        if c["count"] > 1:
            folium.Circle(
                location=[c["center_lat"], c["center_lon"]],
                radius=HOTSPOT_RADIUS_KM * 1000,
                color=c["cls"]["color"],
                fill=True,
                fill_opacity=0.07,
                weight=1.5,
                dash_array="6 4",
                tooltip=f"Cluster: {c['count']} points | Max sev {c['max_sev']} | Avg {c['avg_sev']}",
            ).add_to(cluster_group)
    cluster_group.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    legend = """
    <div style="position:fixed;bottom:28px;right:28px;z-index:9999;
                background:#fff;border:1px solid #ddd;border-radius:6px;
                padding:12px 16px;font-family:'Segoe UI',Arial;font-size:12px;
                box-shadow:0 2px 8px rgba(0,0,0,.12)">
      <div style="font-weight:700;margin-bottom:8px;font-size:13px">Severity Scale</div>
      <div><span style="color:#2e7d32">&#9679;</span> Clean / Low (0–3)</div>
      <div><span style="color:#f57c00">&#9679;</span> Medium (4–6)</div>
      <div><span style="color:#d32f2f">&#9679;</span> High (7–9)</div>
      <div><span style="color:#6a0000">&#9679;</span> Critical (10)</div>
      <div><span style="color:#b71c1c">&#9679;</span> Emergency</div>
    </div>"""
    m.get_root().html.add_child(folium.Element(legend))
    return m._repr_html_()


# ══════════════════════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════════════════════

class ReportLogger:
    def __init__(self, verbose=False, quiet=False):
        self.verbose = verbose
        self.quiet   = quiet

    def info(self, msg):
        if not self.quiet:
            print(msg)

    def verbose_msg(self, msg):
        if self.verbose and not self.quiet:
            print(f"  ℹ {msg}")

    def error(self, msg):
        print(f"  [!] {msg}")

    def success(self, msg):
        if not self.quiet:
            print(f"  ✓ {msg}")


# ══════════════════════════════════════════════════════════════════════════════
#  PDF DELEGATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_pdf(pdf_path, **kwargs):
    try:
        import report_pdf
        return report_pdf.generate_pdf(pdf_path=pdf_path, **kwargs)
    except ImportError as e:
        print(f"  [!] PDF skipped — could not import report_pdf: {e}")
        return False


# ══════════════════════════════════════════════════════════════════════════════
#  HTML TEMPLATE
# ══════════════════════════════════════════════════════════════════════════════

TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ title }}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',Arial,sans-serif;background:#f0f2f5;
     color:#212121;font-size:14px;line-height:1.6}
a{color:#1565c0;text-decoration:none}
a:hover{text-decoration:underline}
table{border-collapse:collapse;width:100%}
th,td{padding:9px 14px;text-align:left;border-bottom:1px solid #e0e0e0;font-size:13px}
th{background:#37474f;color:#fff;font-size:11px;text-transform:uppercase;
   letter-spacing:.5px;font-weight:600}
tr:last-child td{border-bottom:none}
tr:nth-child(even) td{background:#fafafa}

/* Layout */
.page{max-width:1200px;margin:0 auto;padding:32px 24px}
section{margin-bottom:44px}

/* Header */
.report-header{
  background:linear-gradient(135deg,#1a237e 0%,#283593 55%,#1565c0 100%);
  color:#fff;padding:40px 52px}
.report-header h1{font-size:28px;font-weight:700;letter-spacing:.3px;margin-bottom:6px}
.report-header .subtitle{font-size:13px;opacity:.8;margin-bottom:22px}
.report-header .meta-row{display:flex;gap:36px;flex-wrap:wrap;
  border-top:1px solid rgba(255,255,255,.2);padding-top:18px}
.report-header .meta-item{font-size:12px;opacity:.85}
.report-header .meta-item b{display:block;font-size:13px;opacity:1;margin-bottom:2px}

/* Emergency Alert */
.alert-bar{background:#b71c1c;color:#fff;padding:18px 52px}
.alert-bar .alert-title{font-size:14px;font-weight:700;
  text-transform:uppercase;letter-spacing:.5px;margin-bottom:14px}
.alert-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:10px}
.alert-card{background:rgba(255,255,255,.12);border-radius:5px;
  padding:12px 14px;font-size:12.5px;border-left:3px solid rgba(255,255,255,.4)}
.alert-card .ac-id{font-weight:700;font-size:13px;margin-bottom:4px}

/* Section heading */
h2.sh{font-size:15px;font-weight:700;color:#1a237e;
      text-transform:uppercase;letter-spacing:.5px;
      border-bottom:2px solid #1565c0;padding-bottom:8px;margin-bottom:20px}

/* KPI cards */
.kpi-row{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:14px}
.kpi{background:#fff;border-radius:8px;padding:18px 12px;text-align:center;
     box-shadow:0 1px 5px rgba(0,0,0,.09);border-top:3px solid var(--c,#1565c0)}
.kpi .val{font-size:30px;font-weight:800;color:var(--c,#1565c0)}
.kpi .lbl{font-size:11px;color:#757575;margin-top:4px;
          text-transform:uppercase;letter-spacing:.4px}

/* Mission Analysis */
.mission-box{background:#fff;border-radius:8px;padding:28px 32px;
             box-shadow:0 1px 5px rgba(0,0,0,.08);
             border-left:5px solid #1565c0;white-space:pre-wrap;
             font-size:14px;line-height:1.8;color:#333}
.mission-box .ma-section{margin-bottom:16px}
.mission-box .ma-label{font-weight:700;color:#1a237e;font-size:13px;
  text-transform:uppercase;letter-spacing:.4px;margin-bottom:6px}
.mission-meta{display:flex;gap:24px;flex-wrap:wrap;margin-bottom:20px}
.mission-meta .mm{background:#e8eaf6;border-radius:6px;padding:10px 16px;font-size:13px}
.mission-meta .mm b{display:block;font-size:18px;font-weight:800;color:#1a237e}

/* Bars */
.dist-bar-wrap{background:#eeeeee;border-radius:3px;height:10px;
               overflow:hidden;display:inline-block;width:140px;vertical-align:middle}
.dist-bar{height:10px;border-radius:3px}
.bar-wrap{background:#eeeeee;border-radius:3px;height:8px;
          width:120px;overflow:hidden;display:inline-block;vertical-align:middle}
.bar-fill{height:8px;border-radius:3px;background:#1565c0}

/* Severity inline bar */
.sev-inline{display:inline-flex;align-items:center;gap:8px}
.sev-track{background:#eeeeee;border-radius:3px;height:6px;width:80px;overflow:hidden}
.sev-fill{height:6px;border-radius:3px}

/* Badges */
.badge{display:inline-block;padding:2px 10px;border-radius:3px;
       font-size:11px;font-weight:700;color:#fff;letter-spacing:.3px;
       text-transform:uppercase;white-space:nowrap}
.badge-clean{background:#2e7d32}

/* Map */
.map-wrap{border-radius:8px;overflow:hidden;border:1px solid #ddd;
          box-shadow:0 2px 8px rgba(0,0,0,.1)}
.map-wrap iframe,.map-wrap>div{width:100%!important;height:540px!important}
.map-note{font-size:12px;color:#757575;margin-bottom:10px}

/* Cluster cards */
.cluster-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.cluster-card{background:#fff;border-radius:8px;padding:16px 18px;
              box-shadow:0 1px 5px rgba(0,0,0,.08);
              border-left:4px solid var(--cc,#1565c0)}
.cluster-card .cc-header{display:flex;justify-content:space-between;
  align-items:center;margin-bottom:8px}
.cluster-card .cc-num{font-size:22px;font-weight:800;color:var(--cc)}

/* Observation cards (new) */
.obs-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:18px}
.obs-card{background:#fff;border-radius:8px;padding:18px 20px;
          box-shadow:0 1px 5px rgba(0,0,0,.08);
          border-top:3px solid var(--oc,#bbb);position:relative}
.obs-card.clean-card{border-top-color:#2e7d32;opacity:.85}
.obs-rank{position:absolute;top:12px;right:14px;
          font-size:11px;color:#9e9e9e;font-weight:600}
.obs-id{font-size:14px;font-weight:700;margin-bottom:2px}
.obs-ts{font-size:11px;color:#9e9e9e;margin-bottom:10px}
.obs-caption{background:#fafafa;border:1px solid #eeeeee;border-radius:4px;
             padding:8px 12px;font-size:13px;color:#444;margin-bottom:8px;
             font-style:italic}
.obs-summary{background:#e8f4fd;border-left:3px solid #1565c0;border-radius:0 4px 4px 0;
             padding:8px 12px;font-size:12.5px;color:#1a3a52;margin-bottom:10px}
.obs-summary.clean-summary{background:#e8f5e9;border-left-color:#2e7d32;color:#1b4a1e}
.tag{display:inline-block;background:#eceff1;border-radius:3px;
     padding:2px 8px;font-size:11px;margin:2px 2px 2px 0;color:#37474f}
.obs-loc{margin-top:10px;font-size:11px;color:#9e9e9e}
.sev-prog-wrap{background:#eeeeee;border-radius:3px;height:5px;
               width:100%;overflow:hidden;margin:8px 0 10px}
.sev-prog-fill{height:5px;border-radius:3px}

/* Chart */
.chart-wrap{background:#fff;border-radius:8px;padding:20px 24px;
            box-shadow:0 1px 5px rgba(0,0,0,.08)}

/* Trend table */
.trend-bar-wrap{background:#eeeeee;border-radius:3px;height:10px;
                overflow:hidden;width:140px;display:inline-block;vertical-align:middle}
.trend-bar{height:10px;border-radius:3px;background:#1565c0}

/* Sev bar mono */
.sev-bar{display:inline-block;font-family:monospace;font-size:11px;letter-spacing:1px}

/* Footer */
.report-footer{text-align:center;font-size:11px;color:#9e9e9e;
  padding:22px;border-top:1px solid #e0e0e0;background:#fff;margin-top:36px}

/* Print */
@media print {
  body{background:#fff;font-size:12px}
  .report-header{background:#1a237e!important;-webkit-print-color-adjust:exact;
                 print-color-adjust:exact;padding:22px 30px}
  .alert-bar{background:#b71c1c!important;-webkit-print-color-adjust:exact;
             print-color-adjust:exact}
  .map-wrap{display:none}
  .map-print-table{display:block!important}
  .chart-wrap canvas{display:none}
  .page{padding:16px}
  .obs-grid{grid-template-columns:1fr 1fr}
  .kpi-row{grid-template-columns:repeat(5,1fr)}
  .cluster-grid{grid-template-columns:1fr 1fr}
  section{margin-bottom:20px;page-break-inside:avoid}
  .obs-card{page-break-inside:avoid}
  .badge,.kpi,.sev-prog-fill,.dist-bar,.bar-fill,.trend-bar{
    -webkit-print-color-adjust:exact;print-color-adjust:exact}
}
</style>
</head>
<body>

<!-- ══ HEADER ══════════════════════════════════════════ -->
<div class="report-header">
  <h1>{{ title }}</h1>
  <div class="subtitle">{{ subtitle }}</div>
  <div class="meta-row">
    <div class="meta-item"><b>Generated</b>{{ gen_time }}</div>
    <div class="meta-item"><b>Coverage Period</b>{{ stats.date_range }}</div>
    <div class="meta-item"><b>Total Observations</b>{{ stats.total }}</div>
    <div class="meta-item"><b>Areas with Hazards</b>{{ stats.total - stats.clean }}</div>
    <div class="meta-item"><b>Clean Areas</b>{{ stats.clean }} ({{ stats.clean_pct }}%)</div>
    {% if stats.emergency > 0 %}
    <div class="meta-item">
      <b>Emergencies</b>
      <span style="color:#ef9a9a;font-weight:700">{{ stats.emergency }} Detected</span>
    </div>
    {% endif %}
  </div>
</div>

<!-- ══ EMERGENCY ALERT ══════════════════════════════════ -->
{% if emergency_records %}
<div class="alert-bar">
  <div class="alert-title">⚠ Emergency Situations — Immediate Response Required</div>
  <div class="alert-grid">
    {% for r in emergency_records %}
    <div class="alert-card">
      <div class="ac-id">{{ r._id }}</div>
      <div>{{ r._caption }}</div>
      <div style="opacity:.85">Severity: {{ r._score }}/10 &nbsp;|&nbsp; {{ r._ts_fmt }}</div>
      {% if r._objs %}<div style="opacity:.85">{{ r._objs|join(', ') }}</div>{% endif %}
      {% if r._has_loc %}
      <div style="margin-top:4px">
        <a href="{{ r._gmaps }}" target="_blank" style="color:#ef9a9a;font-size:11px">
          View location &rarr;</a>
      </div>
      {% endif %}
    </div>
    {% endfor %}
  </div>
</div>
{% endif %}

<div class="page">

  <!-- ══ 0. MISSION ANALYSIS ══ -->
  {% if mission_analysis %}
  <section>
    <h2 class="sh">0. Mission Analysis &amp; Operational Debrief</h2>
    <div class="mission-meta">
      <div class="mm"><b>{{ stats.total }}</b>Scenes analysed</div>
      <div class="mm"><b style="color:#d32f2f">{{ stats.emergency }}</b>Emergency flags</div>
      <div class="mm"><b style="color:{% if stats.max_sev >= 7 %}#d32f2f{% elif stats.max_sev >= 4 %}#f57c00{% else %}#2e7d32{% endif %}">{{ stats.max_sev }}/10</b>Max severity</div>
      <div class="mm"><b>{{ stats.avg_sev }}/10</b>Avg severity</div>
      {% if stats.top_objs %}
      <div class="mm"><b>{{ stats.top_objs[0][0] }}</b>Most common object</div>
      {% endif %}
    </div>
    <div class="mission-box">{{ mission_analysis }}</div>
  </section>
  {% endif %}

  <!-- ══ 1. EXECUTIVE SUMMARY ══ -->
  <section>
    <h2 class="sh">1. Executive Summary</h2>
    <div class="kpi-row">
      <div class="kpi" style="--c:#1565c0"><div class="val">{{ stats.total }}</div><div class="lbl">Total Scans</div></div>
      <div class="kpi" style="--c:#b71c1c"><div class="val">{{ stats.emergency }}</div><div class="lbl">Emergencies</div></div>
      <div class="kpi" style="--c:#d32f2f"><div class="val">{{ stats.high }}</div><div class="lbl">High Severity</div></div>
      <div class="kpi" style="--c:#f57c00"><div class="val">{{ stats.medium }}</div><div class="lbl">Medium Severity</div></div>
      <div class="kpi" style="--c:#2e7d32"><div class="val">{{ stats.clean }}</div><div class="lbl">Clean Areas</div></div>
      <div class="kpi" style="--c:#2e7d32"><div class="val">{{ stats.clean_pct }}%</div><div class="lbl">Clean Rate</div></div>
      <div class="kpi" style="--c:#6a1b9a"><div class="val">{{ stats.avg_sev }}</div><div class="lbl">Avg Severity</div></div>
      <div class="kpi" style="--c:#d32f2f"><div class="val">{{ stats.max_sev }}</div><div class="lbl">Peak Severity</div></div>
      <div class="kpi" style="--c:#37474f"><div class="val">{{ stats.total_detections }}</div><div class="lbl">Objects Found</div></div>
      <div class="kpi" style="--c:#37474f"><div class="val">{{ stats.unique_types }}</div><div class="lbl">Waste Types</div></div>
    </div>
  </section>

  <!-- ══ 2. WASTE DISTRIBUTION ══ -->
  <section>
    <h2 class="sh">2. Waste Distribution</h2>
    <table>
      <thead>
        <tr><th>Severity Level</th><th>Observations</th><th>% of Total</th><th>Distribution</th></tr>
      </thead>
      <tbody>
        {% for lbl, info in stats.dist.items() %}{% if info.count > 0 %}
        <tr>
          <td><span class="badge" style="background:{{ info.color }}">{{ lbl }}</span></td>
          <td><b>{{ info.count }}</b></td>
          <td>{{ ((info.count / stats.total) * 100)|round }}%</td>
          <td>
            <div class="dist-bar-wrap">
              <div class="dist-bar" style="width:{{ ((info.count / stats.total) * 100)|round }}%;background:{{ info.color }}"></div>
            </div>
          </td>
        </tr>
        {% endif %}{% endfor %}
        {% if stats.emergency > 0 %}
        <tr>
          <td><span class="badge" style="background:#b71c1c">Emergency</span></td>
          <td><b>{{ stats.emergency }}</b></td>
          <td>{{ ((stats.emergency / stats.total) * 100)|round }}%</td>
          <td>
            <div class="dist-bar-wrap">
              <div class="dist-bar" style="width:{{ ((stats.emergency / stats.total) * 100)|round }}%;background:#b71c1c"></div>
            </div>
          </td>
        </tr>
        {% endif %}
      </tbody>
    </table>
    {% if stats.top_objs %}
    <br>
    <table>
      <thead>
        <tr><th>#</th><th>Detected Object / Waste Type</th><th>Count</th><th>Frequency</th><th>Share</th></tr>
      </thead>
      <tbody>
        {% set top_n = stats.top_objs[0][1] %}
        {% for name, cnt in stats.top_objs %}
        <tr>
          <td>{{ loop.index }}</td>
          <td><b>{{ name }}</b></td>
          <td>{{ cnt }}</td>
          <td>
            <div class="bar-wrap"><div class="bar-fill" style="width:{{ ((cnt / top_n) * 100)|round }}%"></div></div>
          </td>
          <td>{{ ((cnt / stats.total_detections) * 100)|round }}%</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
    {% endif %}
  </section>

  <!-- ══ 3. SEVERITY TIMELINE CHART ══ -->
  {% if stats.timeline|length > 1 %}
  <section>
    <h2 class="sh">3. Severity Timeline</h2>
    <div class="chart-wrap">
      <canvas id="timelineChart" height="90"></canvas>
    </div>
    <script>
    (function(){
      const labels = {{ stats.timeline | map(attribute='label') | list | tojson }};
      const scores = {{ stats.timeline | map(attribute='score') | list | tojson }};
      const colors = {{ stats.timeline | map(attribute='color') | list | tojson }};
      new Chart(document.getElementById('timelineChart'), {
        type: 'bar',
        data: {
          labels: labels,
          datasets: [{
            label: 'Severity Score',
            data: scores,
            backgroundColor: colors,
            borderColor: colors,
            borderWidth: 1,
            borderRadius: 3,
          }]
        },
        options: {
          responsive: true,
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                title: (items) => labels[items[0].dataIndex],
                label: (item) => `Severity: ${item.raw}/10`
              }
            }
          },
          scales: {
            y: {
              min: 0, max: 10,
              title: { display: true, text: 'Severity Score (0–10)' },
              ticks: { stepSize: 2 },
              grid: { color: 'rgba(0,0,0,0.05)' }
            },
            x: {
              ticks: { font: { size: 10 }, maxRotation: 45 },
              grid: { display: false }
            }
          }
        }
      });
    })();
    </script>
  </section>
  {% endif %}

  <!-- ══ 4. WASTE HOTSPOT MAP ══ -->
  <section>
    <h2 class="sh">4. Waste Hotspot Map</h2>
    <p class="map-note">
      Toggle layers using the control in the top-right corner.
      Click any marker for full observation details including summary and Google Maps link.
    </p>
    <div class="map-wrap">{{ map_html | safe }}</div>
    <div class="map-print-table" style="display:none">
      <p style="font-size:12px;color:#555;margin-bottom:10px">Interactive map not available in PDF. GPS coordinates below.</p>
      <table>
        <thead><tr><th>ID</th><th>Severity</th><th>Classification</th><th>Latitude</th><th>Longitude</th></tr></thead>
        <tbody>
          {% for r in sorted_records if r._has_loc %}
          <tr>
            <td>{{ r._id }}</td>
            <td><b style="color:{{ r._cls.color }}">{{ r._score }}/10</b></td>
            <td><span class="badge" style="background:{{ r._cls.color }}">{{ r._cls.label }}</span></td>
            <td>{{ r._lat }}</td><td>{{ r._lon }}</td>
          </tr>
          {% endfor %}
        </tbody>
      </table>
    </div>
  </section>

  <!-- ══ 5. HOTSPOT CLUSTERS ══ -->
  <section>
    <h2 class="sh">5. Hotspot Clusters</h2>
    {% if clusters %}
    <p style="font-size:12px;color:#757575;margin-bottom:16px">
      Observations within {{ cluster_radius_m }}m of each other are grouped.
      {{ clusters|length }} cluster(s) identified.
    </p>
    <div class="cluster-grid">
      {% for c in clusters %}
      <div class="cluster-card" style="--cc:{{ c.cls.color }}">
        <div class="cc-header">
          <div>
            <div style="font-size:12px;color:#757575;font-weight:600;
                        text-transform:uppercase;letter-spacing:.4px">
              Cluster {{ loop.index }}{% if c.has_em %} — EMERGENCY{% endif %}
            </div>
            <div style="font-size:13px;font-weight:700;color:{{ c.cls.color }}">
              {{ c.cls.label }} &nbsp;(Max sev {{ c.max_sev }} | Avg {{ c.avg_sev }})
            </div>
          </div>
          <div class="cc-num">{{ c.count }}</div>
        </div>
        <div style="font-size:12px;color:#757575">Centre: {{ c.center_lat }}, {{ c.center_lon }}</div>
        <div style="font-size:12px;color:#555;margin-top:6px">IDs: {{ c.ids | join(', ') }}</div>
        <div style="margin-top:10px">
          <a href="https://www.google.com/maps?q={{ c.center_lat }},{{ c.center_lon }}"
             target="_blank" style="font-size:11px">View cluster centre &rarr;</a>
        </div>
      </div>
      {% endfor %}
    </div>
    {% else %}
    <p style="color:#757575;font-style:italic">No location data available for clustering.</p>
    {% endif %}
  </section>

  <!-- ══ 6. ACTIONABLE TASK LIST ══ -->
  <section>
    <h2 class="sh">6. Actionable Task List</h2>
    <p style="font-size:12px;color:#757575;margin-bottom:14px">
      All {{ sorted_records|length }} observations ranked by priority.
      Emergency situations highlighted in red. Print and check off completed cleanups.
    </p>
    <table>
      <thead>
        <tr>
          <th>#</th><th>Observation ID</th><th>Severity</th><th>Classification</th>
          <th>Caption</th><th>Detected Objects</th><th>GPS Coordinates</th><th>Status</th>
        </tr>
      </thead>
      <tbody>
        {% for r in sorted_records %}
        <tr {% if r._emergency %}style="background-color:#ffebee;font-weight:600"
            {% elif r._is_clean_frame %}style="background-color:#f1f8e9"{% endif %}>
          <td style="font-weight:700;color:#1565c0">{{ loop.index }}</td>
          <td><b>{{ r._id }}</b></td>
          <td>
            <span class="sev-bar" style="color:{{ r._cls.color }}">{{ r._sev_bar }}</span>
            <b style="color:{{ r._cls.color }}"> {{ r._score }}/10</b>
          </td>
          <td>
            <span class="badge" style="background:{{ r._cls.color }}">{{ r._cls.text }}</span>
            {% if r._is_clean_frame %}<span class="badge badge-clean" style="margin-left:4px">CLEAN</span>{% endif %}
          </td>
          <td style="font-size:12px;max-width:200px">{{ r._caption if r._caption != '—' else '—' }}</td>
          <td style="font-size:12px">
            {% if r._objs %}{{ r._objs|join(', ') }}{% else %}<span style="color:#9e9e9e">None</span>{% endif %}
          </td>
          <td style="font-size:12px;white-space:nowrap">
            {% if r._has_loc %}
            <a href="{{ r._gmaps }}" target="_blank">{{ r._lat }}, {{ r._lon }}</a>
            {% else %}<span style="color:#9e9e9e">N/A</span>{% endif %}
          </td>
          <td style="text-align:center;font-size:18px;color:#9e9e9e">☐</td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </section>

  <!-- ══ 7. OBSERVATION CARDS ══ -->
  <section>
    <h2 class="sh">7. Detailed Observation Records</h2>
    <p style="font-size:12px;color:#757575;margin-bottom:18px">
      Per-image breakdown including Qwen-generated summaries and detected objects.
      Clean frames are marked in green.
    </p>
    <div class="obs-grid">
      {% for r in sorted_records %}
      <div class="obs-card {% if r._is_clean_frame %}clean-card{% endif %}"
           style="--oc:{{ r._cls.color }}">
        <div class="obs-rank">#{{ loop.index }}</div>
        <div class="obs-id">{{ r._id }}</div>
        <div class="obs-ts">{{ r._ts_fmt }}
          {% if r._has_loc %}
          &nbsp;·&nbsp; <a href="{{ r._gmaps }}" target="_blank" style="font-size:11px">
            {{ r._lat }}, {{ r._lon }}</a>
          {% endif %}
        </div>

        <!-- Severity bar -->
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px">
          <span class="badge" style="background:{{ r._cls.color }}">{{ r._cls.text }}</span>
          <div class="sev-prog-wrap" style="flex:1">
            <div class="sev-prog-fill" style="width:{{ r._sev_pct }}%;background:{{ r._cls.color }}"></div>
          </div>
          <b style="color:{{ r._cls.color }};font-size:13px">{{ r._score }}/10</b>
        </div>

        <!-- Caption -->
        {% if r._caption and r._caption != '—' %}
        <div class="obs-caption">{{ r._caption }}</div>
        {% endif %}

        <!-- Summary (Qwen-generated) -->
        {% if r._summary_clean %}
        <div class="obs-summary {% if r._is_clean_frame %}clean-summary{% endif %}">
          <span style="font-size:10px;font-weight:700;text-transform:uppercase;
                letter-spacing:.3px;opacity:.7">
            {% if r._is_clean_frame %}Clean frame{% else %}Qwen analysis{% endif %}
          </span><br>
          {{ r._summary_clean }}
        </div>
        {% endif %}

        <!-- Object tags -->
        {% if r._objs %}
        <div style="margin-bottom:6px">
          {% for obj in r._objs %}
          <span class="tag">{{ obj }}</span>
          {% endfor %}
        </div>
        {% else %}
        <div style="font-size:12px;color:#9e9e9e;margin-bottom:6px">No objects detected</div>
        {% endif %}

        {% if r._emergency %}
        <div style="margin-top:8px">
          <span class="badge" style="background:#b71c1c">EMERGENCY — Immediate Action</span>
        </div>
        {% endif %}
      </div>
      {% endfor %}
    </div>
  </section>

  <!-- ══ 8. DAILY WASTE TREND ══ -->
  {% if stats.daily %}
  <section>
    <h2 class="sh">8. Daily Waste Trend</h2>
    {% set max_day = stats.daily|map(attribute='count')|max %}
    <table>
      <thead>
        <tr><th>Date</th><th>Scans</th><th>Avg Severity</th><th>Activity</th></tr>
      </thead>
      <tbody>
        {% for d in stats.daily %}
        <tr>
          <td>{{ d.day }}</td>
          <td><b>{{ d.count }}</b></td>
          <td style="color:{% if d.avg_sev >= 7 %}#d32f2f{% elif d.avg_sev >= 4 %}#f57c00
                            {% else %}#2e7d32{% endif %};font-weight:600">{{ d.avg_sev }}</td>
          <td>
            <div class="trend-bar-wrap">
              <div class="trend-bar"
                   style="width:{{ ((d.count / max_day) * 100)|round }}%;
                          background:{% if d.avg_sev >= 7 %}#d32f2f
                          {% elif d.avg_sev >= 4 %}#f57c00{% else %}#2e7d32{% endif %}">
              </div>
            </div>
            <span style="font-size:11px;margin-left:8px;color:#757575">
              {{ d.count }} scan{{ 's' if d.count != 1 else '' }}
            </span>
          </td>
        </tr>
        {% endfor %}
      </tbody>
    </table>
  </section>
  {% endif %}

</div>

<!-- ══ FOOTER ══ -->
<div class="report-footer">
  Drone Waste Surveillance System &nbsp;&mdash;&nbsp;
  IIT Kharagpur &nbsp;&mdash;&nbsp;
  Generated {{ gen_time }} &nbsp;&mdash;&nbsp;
  {{ stats.total }} observations &nbsp;&mdash;&nbsp;
  Coverage: {{ stats.date_range }}
</div>

</body>
</html>"""


# ══════════════════════════════════════════════════════════════════════════════
#  DETERMINISTIC MISSION ANALYSIS
#  Generates a structured plain-English debrief from the JSON data alone —
#  no Qwen, no session_state, always present in the report.
#  When app.py passes a Qwen-generated text, that overrides this fallback.
# ══════════════════════════════════════════════════════════════════════════════

def build_mission_analysis(records, stats, clusters):
    """
    Produce a structured mission debrief from the enriched records.
    Returns a plain-text string that renders in the mission-box HTML div
    and the PDF wrapped_text block.
    """
    total    = stats["total"]
    avg_sev  = stats["avg_sev"]
    max_sev  = stats["max_sev"]
    em_cnt   = stats["emergency"]
    clean_n  = stats["clean"]
    top_objs = stats["top_objs"]

    hazard_records = [r for r in records if not r["_is_clean_frame"]]
    clean_records  = [r for r in records if r["_is_clean_frame"]]

    # ── OVERALL SITUATION ────────────────────────────────────────────────────
    if total == 0:
        return "No observation records found."

    sev_label = (
        "critical" if max_sev >= 9 else
        "severe"   if max_sev >= 7 else
        "moderate" if max_sev >= 4 else
        "low-level"
    )

    top_obj_str = ""
    if top_objs:
        top_obj_str = (
            f" The most frequently detected materials were "
            f"{top_objs[0][0]} ({top_objs[0][1]} occurrence{'s' if top_objs[0][1] > 1 else ''})"
        )
        if len(top_objs) > 1:
            top_obj_str += f" and {top_objs[1][0]} ({top_objs[1][1]} occurrence{'s' if top_objs[1][1] > 1 else ''})."
        else:
            top_obj_str += "."

    situation = (
        f"OVERALL SITUATION\n"
        f"The drone mission analysed {total} scene{'s' if total > 1 else ''} across the "
        f"surveillance area, covering the period {stats['date_range']}. "
        f"Of these, {len(hazard_records)} scene{'s' if len(hazard_records) != 1 else ''} "
        f"contain{'s' if len(hazard_records) == 1 else ''} waste or hazardous material, "
        f"with an average severity of {avg_sev}/10 and a peak of {max_sev}/10 — "
        f"indicating {sev_label} contamination across the monitored zones.{top_obj_str}"
    )
    if clean_n > 0:
        situation += (
            f" {clean_n} scene{'s' if clean_n > 1 else ''} "
            f"{'were' if clean_n > 1 else 'was'} assessed as clean with no detectable hazards."
        )
    if em_cnt > 0:
        situation += f" {em_cnt} EMERGENCY situation{'s' if em_cnt > 1 else ''} requiring immediate intervention {'were' if em_cnt > 1 else 'was'} identified."

    # ── HOTSPOTS ─────────────────────────────────────────────────────────────
    priority_records = sorted(
        hazard_records,
        key=lambda r: (-r["_emergency"], -r["_score"])
    )

    hotspot_lines = []
    for r in priority_records[:5]:   # top 5 priority sites
        obj_str  = ", ".join(r["_objs"][:3]) if r["_objs"] else "unspecified waste"
        loc_str  = f"[{r['_lat']:.4f}, {r['_lon']:.4f}]" if r["_has_loc"] else "location unrecorded"
        em_tag   = " [EMERGENCY]" if r["_emergency"] else ""
        hotspot_lines.append(
            f"  - {r['_id']}{em_tag}: Severity {r['_score']}/10 at {loc_str}. "
            f"Detected: {obj_str}. {r['_caption'][:80]}."
        )

    # Multi-point clusters are especially noteworthy
    multi_clusters = [c for c in clusters if c["count"] > 1]
    cluster_note = ""
    if multi_clusters:
        c = multi_clusters[0]
        cluster_note = (
            f"\n  The highest-density cluster contains {c['count']} overlapping observations "
            f"centred at [{c['center_lat']}, {c['center_lon']}] with a peak severity of "
            f"{c['max_sev']}/10, suggesting a persistent or recurring waste accumulation zone."
        )

    hotspots = (
        "HOTSPOTS — PRIORITY SITES\n"
        + "\n".join(hotspot_lines)
        + cluster_note
    )

    # ── RECOMMENDED ACTIONS ───────────────────────────────────────────────────
    actions = []
    action_num = 1

    if em_cnt > 0:
        em_ids = [r["_id"] for r in records if r["_emergency"]]
        actions.append(
            f"  {action_num}. IMMEDIATE: Dispatch emergency response teams to "
            f"{', '.join(em_ids)} — emergency-level contamination confirmed."
        )
        action_num += 1

    critical_sites = [r for r in priority_records if r["_score"] >= 7 and not r["_emergency"]]
    if critical_sites:
        site_list = ", ".join(r["_id"] for r in critical_sites[:3])
        actions.append(
            f"  {action_num}. HIGH PRIORITY: Deploy waste collection and cleanup crews to "
            f"{site_list} (severity 7–10/10). Coordinate with municipal waste management."
        )
        action_num += 1

    medium_sites = [r for r in priority_records if 4 <= r["_score"] <= 6]
    if medium_sites:
        site_list = ", ".join(r["_id"] for r in medium_sites[:3])
        actions.append(
            f"  {action_num}. MEDIUM PRIORITY: Schedule routine cleanup at "
            f"{site_list} (severity 4–6/10) within 48–72 hours."
        )
        action_num += 1

    if multi_clusters:
        c = multi_clusters[0]
        actions.append(
            f"  {action_num}. Install waste collection bins and signage near the high-density "
            f"cluster at [{c['center_lat']:.4f}, {c['center_lon']:.4f}] to prevent recurrence."
        )
        action_num += 1

    if top_objs:
        dominant = top_objs[0][0]
        actions.append(
            f"  {action_num}. Target {dominant.lower()} specifically — this is the most "
            f"prevalent waste type across the mission zone. Coordinate with recycling facilities."
        )
        action_num += 1

    actions.append(
        f"  {action_num}. Schedule a follow-up drone survey within 7 days after cleanup "
        f"to verify remediation and update the surveillance database."
    )

    recommended = "RECOMMENDED ACTIONS\n" + "\n".join(actions)

    return f"{situation}\n\n{hotspots}\n\n{recommended}"


# ══════════════════════════════════════════════════════════════════════════════
#  GENERATE
# ══════════════════════════════════════════════════════════════════════════════

def generate(input_path, output_path, title=DEFAULT_TITLE,
             subtitle=DEFAULT_SUBTITLE, make_pdf=True,
             cluster_radius_km=HOTSPOT_RADIUS_KM,
             mission_analysis=None,   # NEW: plain-text debrief from app.py
             verbose=False, quiet=False):
    """
    Main entry point.  Called from app.py as:
        generate(input_path=..., output_path=..., make_pdf=True,
                 mission_analysis=analysis_text)
    """
    log = ReportLogger(verbose=verbose, quiet=quiet)

    log.info(f"[1/7] Loading {input_path.name} ...")
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as e:
        log.error(f"Invalid JSON: {e}")
        raise SystemExit("[!] Failed to load JSON.")
    except Exception as e:
        log.error(f"Read error: {e}")
        raise SystemExit("[!] Failed to read input.")

    if isinstance(raw, dict):
        for k in ("data", "records", "observations", "results", "items"):
            if k in raw and isinstance(raw[k], list):
                raw = raw[k]
                break

    if not isinstance(raw, list) or len(raw) == 0:
        raise SystemExit("[!] JSON must be a non-empty list of records.")

    log.success(f"Loaded {len(raw)} record(s)")

    log.info(f"[2/7] Enriching {len(raw)} records ...")
    records = enrich(raw)

    with_loc = sum(1 for r in records if r["_has_loc"])
    em_cnt   = sum(1 for r in records if r["_emergency"])
    cl_cnt   = sum(1 for r in records if r["_is_clean_frame"])

    log.verbose_msg(f"{with_loc}/{len(records)} records have GPS")
    if em_cnt:
        log.verbose_msg(f"⚠ {em_cnt} emergency situation(s)")
    if cl_cnt:
        log.verbose_msg(f"{cl_cnt} clean-frame record(s)")

    sorted_records   = sorted(records, key=lambda r: (not r["_emergency"], -r["_score"]))
    emergency_records = [r for r in sorted_records if r["_emergency"]]

    log.info("[3/7] Computing statistics ...")
    stats = compute_stats(records)

    log.info(f"[4/7] Clustering (radius: {cluster_radius_km*1000:.0f}m) ...")
    clusters = find_clusters(records, radius_km=cluster_radius_km)
    log.verbose_msg(f"{len(clusters)} cluster(s), "
                    f"{sum(1 for c in clusters if c['count'] > 1)} multi-point")

    log.info("[5/7] Building map ...")
    map_html = build_map(records, clusters)

    log.info("[6/7] Rendering HTML ...")
    gen_time = datetime.now().strftime("%d %B %Y, %H:%M")

    # Use Qwen-generated debrief if provided; otherwise compute deterministically
    final_analysis = (mission_analysis or "").strip()
    if not final_analysis:
        log.verbose_msg("No Qwen analysis provided — computing deterministic debrief ...")
        final_analysis = build_mission_analysis(records, stats, clusters)

    html = Template(TEMPLATE).render(
        title             = title,
        subtitle          = subtitle,
        gen_time          = gen_time,
        stats             = stats,
        sorted_records    = sorted_records,
        emergency_records = emergency_records,
        clusters          = clusters,
        cluster_radius_m  = int(cluster_radius_km * 1000),
        map_html          = map_html,
        mission_analysis  = final_analysis,
    )

    output_path.write_text(html, encoding="utf-8")
    log.success("HTML report saved")

    if not quiet:
        print(f"\n{'═'*56}")
        print(f"  HTML    :  {output_path.resolve()}")
        print(f"  Records :  {stats['total']}")
        print(f"  Alerts  :  {stats['emergency']} emergency")
        print(f"  Clean   :  {stats['clean']} ({stats['clean_pct']}%)")
        print(f"  Clusters:  {len(clusters)}")

    if make_pdf:
        log.info("[7/7] Generating PDF ...")
        pdf_path = output_path.with_suffix(".pdf")
        ok = generate_pdf(
            pdf_path          = pdf_path,
            title             = title,
            subtitle          = subtitle,
            stats             = stats,
            sorted_records    = sorted_records,
            emergency_records = emergency_records,
            clusters          = clusters,
            cluster_radius_m  = int(cluster_radius_km * 1000),
            mission_analysis  = final_analysis,
        )
        if ok and not quiet:
            print(f"  PDF     :  {pdf_path.resolve()}")

    if not quiet:
        print(f"{'═'*56}")


def main():
    p = argparse.ArgumentParser(description="Drone Waste Surveillance Report Generator")
    p.add_argument("--input",  required=True)
    p.add_argument("--out",    default=None)
    p.add_argument("--title",  default=DEFAULT_TITLE)
    p.add_argument("--subtitle", default=DEFAULT_SUBTITLE)
    p.add_argument("--cluster-radius", type=float, default=HOTSPOT_RADIUS_KM * 1000)
    p.add_argument("--no-pdf", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-q", "--quiet",   action="store_true")
    args = p.parse_args()

    if args.verbose and args.quiet:
        raise SystemExit("[!] Cannot use --verbose and --quiet together")

    inp = Path(args.input)
    if not inp.exists() or not inp.is_file():
        raise SystemExit(f"[!] File not found: {inp}")

    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.out) if args.out else inp.parent / f"waste_report_{ts}.html"
    out.parent.mkdir(parents=True, exist_ok=True)

    generate(inp, out, args.title, args.subtitle,
             make_pdf=not args.no_pdf,
             cluster_radius_km=args.cluster_radius / 1000,
             verbose=args.verbose, quiet=args.quiet)


if __name__ == "__main__":
    main()