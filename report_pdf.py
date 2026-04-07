"""
report_pdf.py
=============
fpdf2-based PDF generator for the Drone Waste Surveillance Report.
Called from generate_report.py — do not run directly.

New in this version
-------------------
  • Section 0  — Mission Analysis debrief page (plain-text, word-wrapped)
  • Section 7  — Detailed observation records table (summary + objects)
  • Clean-frame rows highlighted in green in all tables
  • Severity timeline bar chart (matplotlib, embedded as PNG)
  • Cluster avg_sev shown alongside max_sev
  • Better `safe()` with extended Unicode map

Install: pip install fpdf2 matplotlib
"""

from pathlib import Path
from datetime import datetime
import tempfile
import os
import math
import textwrap

# ── Colour palette ────────────────────────────────────────────────────────────
C_NAVY   = (26,  35, 126)
C_BLUE   = (21, 101, 192)
C_RED    = (183,  28,  28)
C_ORANGE = (230, 119,   0)
C_GREEN  = (46,  125,  50)
C_DARK   = (33,   33,  33)
C_GREY   = (97,   97,  97)
C_LGREY  = (238, 238, 238)
C_WHITE  = (255, 255, 255)
C_LGREEN = (232, 245, 233)  # light green for clean rows

_SEV_HEX = {
    "Clean":     "#2e7d32",
    "Low":       "#388e3c",
    "Medium":    "#f57c00",
    "High":      "#d32f2f",
    "Critical":  "#6a0000",
    "Emergency": "#b71c1c",
    "Unknown":   "#9e9e9e",
}

SEV_COLORS = {
    "Clean":     C_GREEN,
    "Low":       C_GREEN,
    "Medium":    C_ORANGE,
    "High":      (211,  47,  47),
    "Critical":  (106,   0,   0),
    "Emergency": C_RED,
    "Unknown":   (120, 120, 120),
}

SEVERITY_BANDS = [
    (0,  0,  "Clean",    "#2e7d32"),
    (1,  3,  "Low",      "#388e3c"),
    (4,  6,  "Medium",   "#f57c00"),
    (7,  9,  "High",     "#d32f2f"),
    (10, 99, "Critical", "#6a0000"),
]


# ══════════════════════════════════════════════════════════════════════════════
#  TEXT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

_UNICODE_MAP = str.maketrans({
    "\u2014": "-",  "\u2013": "-",  "\u2012": "-",
    "\u2502": "|",  "\u2192": "->", "\u2190": "<-",
    "\u25a0": "*",  "\u25a1": "o",  "\u2550": "=",  "\u2551": "|",
    "\u2018": "'",  "\u2019": "'",  "\u201c": '"',  "\u201d": '"',
    "\u2026": "...", "\u00e2": "a",
    "\u2713": "OK", "\u2718": "X",  "\u26a0": "!",
})


def safe(txt: str) -> str:
    """Sanitise text for fpdf2 Helvetica (Latin-1 encoding)."""
    if not txt:
        return ""
    txt = str(txt).translate(_UNICODE_MAP)
    return txt.encode("latin-1", errors="ignore").decode("latin-1")


def hex_to_rgb(hex_color: str):
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


# ══════════════════════════════════════════════════════════════════════════════
#  MAP IMAGE (matplotlib scatter plot)
# ══════════════════════════════════════════════════════════════════════════════

def build_map_image(sorted_records, clusters, img_path, cluster_radius_m=400):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.patches import Circle
    except ImportError:
        return False

    located = [r for r in sorted_records if r.get("_has_loc")]
    if not located:
        return False

    lats = [r["_lat"] for r in located]
    lons = [r["_lon"] for r in located]
    radius_deg = (cluster_radius_m / 1000) / 111.0

    fig, ax = plt.subplots(figsize=(11, 8), dpi=110)
    ax.set_facecolor("#eef2f7")
    fig.patch.set_facecolor("#ffffff")
    ax.grid(True, color="#cccccc", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)

    for c in clusters:
        if c["count"] > 1:
            col = _SEV_HEX.get(c["cls"]["label"], "#9e9e9e")
            ax.add_patch(Circle((c["center_lon"], c["center_lat"]), radius_deg,
                                color=col, alpha=0.12, linewidth=1.4,
                                linestyle="--", fill=True, zorder=2))
            ax.add_patch(Circle((c["center_lon"], c["center_lat"]), radius_deg,
                                edgecolor=col, facecolor="none",
                                linewidth=1.4, linestyle="--", zorder=3))

    seen_labels = set()
    for r in located:
        label = r["_cls"]["label"]
        col   = _SEV_HEX.get(label, "#9e9e9e")
        size  = 60 + r["_score"] * 18
        mk    = "*" if r["_emergency"] else ("D" if r.get("_is_clean_frame") else "o")
        ax.scatter(r["_lon"], r["_lat"], c=col, s=size, marker=mk, zorder=5,
                   alpha=0.88, edgecolors="white", linewidths=0.8,
                   label=label if label not in seen_labels else "")
        seen_labels.add(label)
        ax.annotate(r["_id"], (r["_lon"], r["_lat"]),
                    textcoords="offset points", xytext=(5, 4),
                    fontsize=6.5, color="#333333", fontfamily="monospace", zorder=6)

    lat_pad = max((max(lats) - min(lats)) * 0.18, radius_deg * 2)
    lon_pad = max((max(lons) - min(lons)) * 0.18, radius_deg * 2)
    ax.set_xlim(min(lons) - lon_pad, max(lons) + lon_pad)
    ax.set_ylim(min(lats) - lat_pad, max(lats) + lat_pad)
    ax.set_xlabel("Longitude", fontsize=9, color="#555555")
    ax.set_ylabel("Latitude",  fontsize=9, color="#555555")
    ax.set_title("Waste Observation Hotspot Map", fontsize=14,
                 fontweight="bold", color="#1a237e", pad=14)
    ax.tick_params(labelsize=8, colors="#555555")

    legend_handles = [mpatches.Patch(color=col, label=lbl)
                      for lbl, col in _SEV_HEX.items() if lbl in seen_labels]
    legend_handles.append(
        mpatches.Patch(facecolor="#888888", alpha=0.15, edgecolor="#888888",
                       linestyle="--", label=f"Cluster Zone ({cluster_radius_m}m)"))
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8,
              framealpha=0.92, title="Severity", title_fontsize=8.5, edgecolor="#cccccc")

    n_clusters = sum(1 for c in clusters if c["count"] > 1)
    ax.text(0.99, 0.01, f"{len(located)} points  |  {n_clusters} multi-point clusters",
            transform=ax.transAxes, fontsize=7.5, color="#888888", ha="right", va="bottom")

    plt.tight_layout()
    plt.savefig(img_path, dpi=110, bbox_inches="tight",
                facecolor="#ffffff", edgecolor="none")
    plt.close(fig)
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  SEVERITY TIMELINE CHART (matplotlib bar chart for PDF)
# ══════════════════════════════════════════════════════════════════════════════

def build_timeline_chart(timeline, img_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    if not timeline:
        return False

    labels = [t["label"] for t in timeline]          # timestamp "03-18 10:16"
    ids    = [t["id"]    for t in timeline]           # image_id  "img19.jpg"
    scores = [t["score"] for t in timeline]
    colors = [t["color"] for t in timeline]

    fig, ax = plt.subplots(figsize=(12, 4), dpi=110)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8f9fc")

    bars = ax.bar(range(len(scores)), scores, color=colors, width=0.7,
                  edgecolor="white", linewidth=0.5, zorder=3)

    # Two-line x-tick: "img19.jpg\n03-18 10:16"
    combined_labels = [f"{img_id}\n{ts}" for img_id, ts in zip(ids, labels)]
    ax.set_xticks(range(len(combined_labels)))
    ax.set_xticklabels(combined_labels, rotation=30, ha="right", fontsize=7)
    ax.set_ylim(0, 11)
    ax.set_ylabel("Severity (0-10)", fontsize=9, color="#555")
    ax.set_title("Severity Timeline — All Observations", fontsize=12,
                 fontweight="bold", color="#1a237e", pad=10)
    ax.axhline(y=7, color="#d32f2f", linestyle="--", linewidth=0.8, alpha=0.6, zorder=2,
               label="High threshold (7)")
    ax.axhline(y=4, color="#f57c00", linestyle="--", linewidth=0.8, alpha=0.4, zorder=2,
               label="Medium threshold (4)")
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.5, zorder=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#555", labelsize=7)

    # Score labels on bars
    for bar, score in zip(bars, scores):
        if score > 0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                    str(score), ha="center", va="bottom", fontsize=7,
                    fontweight="bold", color="#222")

    plt.tight_layout()
    plt.savefig(img_path, dpi=110, bbox_inches="tight",
                facecolor="#ffffff", edgecolor="none")
    plt.close(fig)
    return True


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN PDF FUNCTION
# ══════════════════════════════════════════════════════════════════════════════

def generate_pdf(pdf_path: Path,
                 title: str,
                 subtitle: str,
                 stats: dict,
                 sorted_records: list,
                 emergency_records: list,
                 clusters: list,
                 cluster_radius_m: int,
                 mission_analysis: str = "") -> bool:
    try:
        from fpdf import FPDF, XPos, YPos
    except ImportError:
        print("  [!] PDF skipped — run: pip install fpdf2")
        return False

    try:
        class WastePDF(FPDF):
            def __init__(self, report_title):
                super().__init__(orientation="P", unit="mm", format="A4")
                self._rtitle = report_title

            def header(self):
                pass  # handled manually

            def footer(self):
                self.set_y(-13)
                self.set_font("Helvetica", "I", 8)
                self.set_text_color(*C_GREY)
                self.cell(0, 5, safe(f"{self._rtitle}  -  Page {self.page_no()}"), align="C")

        pdf = WastePDF(title)
        pdf.set_auto_page_break(auto=True, margin=16)
        pdf.set_margins(16, 16, 16)

        # ── helpers ───────────────────────────────────────────────────────────

        def new_page(section_label=""):
            pdf.add_page()
            pdf.set_fill_color(*C_NAVY)
            pdf.rect(0, 0, 210, 20, style="F")
            pdf.set_y(4); pdf.set_x(16)
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(*C_WHITE)
            pdf.cell(0, 7, safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            if section_label:
                pdf.set_x(16)
                pdf.set_font("Helvetica", "", 8)
                pdf.set_text_color(180, 200, 255)
                pdf.cell(0, 4, safe(section_label), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.set_y(24)
            pdf.set_text_color(*C_DARK)

        def sh(txt):
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(*C_NAVY)
            pdf.set_fill_color(232, 234, 246)
            pdf.rect(16, pdf.get_y(), 178, 7, style="F")
            pdf.set_x(18)
            pdf.cell(0, 7, safe(txt), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
            pdf.set_text_color(*C_DARK)

        def thead(cols, widths, fill=C_NAVY):
            pdf.set_font("Helvetica", "B", 7.5)
            pdf.set_fill_color(*fill)
            pdf.set_text_color(*C_WHITE)
            for c, w in zip(cols, widths):
                pdf.cell(w, 6, safe(c), border=0, fill=True,
                         new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.ln(6)
            pdf.set_text_color(*C_DARK)

        def trow(vals, widths, alt, rgb_badge=None, badge_idx=None,
                 row_bg=None):
            bg = row_bg if row_bg else (C_LGREY if alt else C_WHITE)
            pdf.set_fill_color(*bg)
            pdf.set_font("Helvetica", "", 7.5)
            for i, (v, w) in enumerate(zip(vals, widths)):
                if i == badge_idx and rgb_badge:
                    bx, by = pdf.get_x(), pdf.get_y()
                    pdf.cell(w, 6, "", fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
                    pdf.set_xy(bx, by)
                    pdf.set_fill_color(*rgb_badge)
                    pdf.set_text_color(*C_WHITE)
                    pdf.set_font("Helvetica", "B", 7)
                    pdf.cell(w, 6, safe(str(v)[:14]), fill=True,
                             new_x=XPos.RIGHT, new_y=YPos.TOP)
                    pdf.set_text_color(*C_DARK)
                    pdf.set_font("Helvetica", "", 7.5)
                    pdf.set_fill_color(*bg)
                else:
                    pdf.cell(w, 6, safe(str(v)), fill=True,
                             new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.ln(6)

        def kpi_boxes(items):
            bw = 178 / len(items)
            x0 = 16; y0 = pdf.get_y()
            for lbl, val, col in items:
                pdf.set_fill_color(*col)
                pdf.rect(x0, y0, bw - 1, 16, style="F")
                pdf.set_xy(x0 + 1, y0 + 2)
                pdf.set_font("Helvetica", "B", 15)
                pdf.set_text_color(*C_WHITE)
                pdf.cell(bw - 2, 8, safe(str(val)), align="C",
                         new_x=XPos.RIGHT, new_y=YPos.TOP)
                pdf.set_xy(x0 + 1, y0 + 10)
                pdf.set_font("Helvetica", "", 6.5)
                pdf.cell(bw - 2, 4, safe(lbl.upper()), align="C",
                         new_x=XPos.RIGHT, new_y=YPos.TOP)
                x0 += bw
            pdf.ln(20)

        def render_mission_analysis(text):
            margin_left = 16
            page_width = 210
            usable_width = page_width - 2 * margin_left

            sections = {}
            current_key = "INTRO"
            sections[current_key] = []

            for line in text.split("\n"):
                line = line.strip()

                if line.upper() in [
                    "OVERALL SITUATION",
                    "HOTSPOTS - PRIORITY SITES",
                    "RECOMMENDED ACTIONS",
                    "FOLLOW-UP STRATEGY"
                ]:
                    current_key = line.upper()
                    sections[current_key] = []
                else:
                    sections[current_key].append(line)

            for key, lines in sections.items():

                if key != "INTRO":
                    pdf.set_font("Helvetica", "B", 10)
                    pdf.set_text_color(*C_NAVY)
                    pdf.set_x(margin_left)
                    pdf.cell(0, 6, key, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                    pdf.ln(1)

                pdf.set_font("Helvetica", "", 9)
                pdf.set_text_color(*C_DARK)

                for line in lines:
                    if not line:
                        pdf.ln(2)
                        continue

                    # Bullet
                    if line.startswith("-"):
                        pdf.set_x(margin_left + 4)
                        pdf.multi_cell(usable_width - 4, 5, safe("- " + line[1:].strip()))

                    # Numbered
                    elif line[0].isdigit() and "." in line:
                        pdf.set_x(margin_left + 4)
                        pdf.multi_cell(usable_width - 4, 5, safe(line))

                    # Normal text
                    else:
                        pdf.set_x(margin_left)
                        pdf.multi_cell(usable_width, 5, safe(line))

                pdf.ln(3)

        # ══════════════════════════════════════════════════════════════════════
        # COVER PAGE
        # ══════════════════════════════════════════════════════════════════════
        pdf.add_page()
        pdf.set_fill_color(*C_NAVY)
        pdf.rect(0, 0, 210, 75, style="F")

        pdf.set_y(22)
        pdf.set_font("Helvetica", "B", 20)
        pdf.set_text_color(*C_WHITE)
        pdf.cell(0, 11, safe(title), align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_text_color(180, 210, 255)
        pdf.cell(0, 7, safe(subtitle), align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_y(60)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(200, 225, 255)
        gen_ts = datetime.now().strftime("%d %B %Y, %H:%M")
        pdf.cell(0, 5,
                 safe(f"Generated: {gen_ts}  |  Coverage: {stats['date_range']}"),
                 align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        if emergency_records:
            pdf.set_y(78)
            pdf.set_fill_color(*C_RED)
            pdf.set_text_color(*C_WHITE)
            pdf.set_font("Helvetica", "B", 10)
            pdf.cell(0, 9,
                     f"  {len(emergency_records)} EMERGENCY SITUATION(S) DETECTED  ",
                     fill=True, align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(3)
        else:
            pdf.set_y(82)

        pdf.ln(4)
        kpi_boxes([
            ("Total Scans",   stats["total"],     C_BLUE),
            ("Emergencies",   stats["emergency"], C_RED),
            ("High Severity", stats["high"],      (211, 47, 47)),
            ("Medium",        stats["medium"],    C_ORANGE),
            ("Clean Rate",    f"{stats['clean_pct']}%", C_GREEN),
        ])
        kpi_boxes([
            ("Clean Areas",   stats["clean"],            C_GREEN),
            ("Avg Severity",  stats["avg_sev"],          (106, 27, 154)),
            ("Peak Severity", stats["max_sev"],          C_RED),
            ("Objects Found", stats["total_detections"], (55, 71, 79)),
            ("Waste Types",   stats["unique_types"],     (55, 71, 79)),
        ])

        # Table of contents
        pdf.set_y(pdf.get_y() + 4)
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(*C_NAVY)
        pdf.cell(0, 7, "Contents", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*C_DARK)
        toc = [
            "0.  Mission Analysis & Operational Debrief" if mission_analysis else None,
            "1.  Executive Summary",
            "2.  Waste Distribution",
            "3.  Severity Timeline Chart",
            "4.  Hotspot Map",
            "5.  Hotspot Clusters",
            "6.  Actionable Task List (Priority Ranking + Field Checklist)",
            "7.  Detailed Observation Records",
            "8.  Daily Waste Trend",
        ]
        for item in toc:
            if item:
                pdf.set_x(20)
                pdf.cell(0, 6, item, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # ══════════════════════════════════════════════════════════════════════
        # SECTION 0 — MISSION ANALYSIS
        # ══════════════════════════════════════════════════════════════════════
        if mission_analysis:
            new_page("Mission Analysis & Operational Debrief")
            sh("0. Mission Analysis & Operational Debrief")

            # Stats summary line
            stats_line = (f"Scenes: {stats['total']}  |  "
                          f"Emergency: {stats['emergency']}  |  "
                          f"Max severity: {stats['max_sev']}/10  |  "
                          f"Avg severity: {stats['avg_sev']}/10")
            pdf.set_font("Helvetica", "I", 8.5)
            pdf.set_text_color(*C_GREY)
            pdf.cell(0, 5, safe(stats_line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(4)

            # Top accent bar
            pdf.set_fill_color(232, 234, 246)
            pdf.rect(16, pdf.get_y(), 178, 4, style="F")
            pdf.ln(6)
            # Render with auto page-break — fpdf2 handles overflow automatically
            # since set_auto_page_break(auto=True) is active
            render_mission_analysis(mission_analysis)

        # ══════════════════════════════════════════════════════════════════════
        # EMERGENCY PAGE
        # ══════════════════════════════════════════════════════════════════════
        if emergency_records:
            new_page("Emergency Alert")
            pdf.set_fill_color(*C_RED)
            pdf.set_text_color(*C_WHITE)
            pdf.set_font("Helvetica", "B", 10)
            pdf.rect(16, pdf.get_y(), 178, 8, style="F")
            pdf.set_x(18)
            pdf.cell(0, 8, "EMERGENCY SITUATIONS - IMMEDIATE ACTION REQUIRED",
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(3)
            cols = ["ID", "Score", "Caption", "Objects", "Timestamp", "Coordinates"]
            ws   = [28, 14, 52, 40, 26, 30]
            thead(cols, ws, fill=C_RED)
            for i, r in enumerate(emergency_records):
                objs = ", ".join(r["_objs"][:3]) if r["_objs"] else "N/A"
                loc  = f"{r['_lat']:.4f},{r['_lon']:.4f}" if r["_has_loc"] else "N/A"
                trow([safe(r["_id"]), f"{r['_score']}/10",
                      safe(r["_caption"][:38]), safe(objs[:32]),
                      safe(r["_ts_fmt"][:16]), loc],
                     ws, alt=(i % 2 == 0))

        # ══════════════════════════════════════════════════════════════════════
        # HOTSPOT MAP
        # ══════════════════════════════════════════════════════════════════════
        _map_tmp = tempfile.mktemp(suffix=".png")
        _map_ok  = build_map_image(sorted_records, clusters, _map_tmp, cluster_radius_m)

        if _map_ok:
            new_page("Hotspot Map")
            sh("4. Waste Hotspot Map")
            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_text_color(*C_GREY)
            pdf.cell(0, 5,
                     safe(f"GPS scatter map  |  {cluster_radius_m}m cluster zones  "
                          f"|  marker size = severity"),
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
            img_w, img_h = 178, 133
            pdf.image(_map_tmp, x=(210 - img_w) / 2, y=pdf.get_y(), w=img_w, h=img_h)
            pdf.ln(img_h + 4)
            pdf.set_text_color(*C_GREY)
            pdf.set_font("Helvetica", "I", 7.5)
            pdf.cell(0, 4,
                     "Circles = hotspot cluster zones  |  Star = emergency  |  Diamond = clean frame",
                     align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            try:
                os.remove(_map_tmp)
            except Exception:
                pass
        else:
            new_page("Hotspot Map")
            sh("4. Waste Hotspot Map")
            pdf.set_font("Helvetica", "", 9)
            pdf.set_text_color(*C_GREY)
            pdf.cell(0, 8, "Map unavailable (pip install matplotlib).",
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # ══════════════════════════════════════════════════════════════════════
        # SEVERITY TIMELINE CHART
        # ══════════════════════════════════════════════════════════════════════
        timeline = stats.get("timeline", [])
        _chart_tmp = tempfile.mktemp(suffix=".png")
        _chart_ok  = build_timeline_chart(timeline, _chart_tmp)

        if _chart_ok:
            new_page("Severity Timeline")
            sh("3. Severity Timeline")
            pdf.image(_chart_tmp, x=16, y=pdf.get_y(), w=178, h=60)
            pdf.ln(64)
            try:
                os.remove(_chart_tmp)
            except Exception:
                pass

        # ══════════════════════════════════════════════════════════════════════
        # EXECUTIVE SUMMARY + DISTRIBUTION
        # ══════════════════════════════════════════════════════════════════════
        new_page("Executive Summary")
        sh("1. Executive Summary")
        kpi_boxes([
            ("Total Scans",   stats["total"],     C_BLUE),
            ("Emergencies",   stats["emergency"], C_RED),
            ("High Severity", stats["high"],      (211, 47, 47)),
            ("Medium",        stats["medium"],    C_ORANGE),
            ("Clean Areas",   stats["clean"],     C_GREEN),
        ])
        kpi_boxes([
            ("Clean Rate",    f"{stats['clean_pct']}%",  C_GREEN),
            ("Avg Severity",  stats["avg_sev"],          (106, 27, 154)),
            ("Peak Severity", stats["max_sev"],          C_RED),
            ("Objects Found", stats["total_detections"], (55, 71, 79)),
            ("Waste Types",   stats["unique_types"],     (55, 71, 79)),
        ])

        sh("2. Waste Distribution")
        cols = ["Severity Level", "Observations", "% of Total", "Bar"]
        ws   = [45, 28, 30, 75]
        thead(cols, ws)
        total = stats["total"] or 1

        dist_rows = [(lbl, stats["dist"].get(lbl, {}).get("count", 0), hex_to_rgb(col_hex))
                     for _, _, lbl, col_hex in SEVERITY_BANDS
                     if stats["dist"].get(lbl, {}).get("count", 0) > 0]
        if stats["emergency"] > 0:
            dist_rows.append(("Emergency", stats["emergency"], C_RED))

        for i, (lbl, cnt, rgb) in enumerate(dist_rows):
            pct = cnt / total
            bg  = C_LGREY if i % 2 == 0 else C_WHITE
            pdf.set_fill_color(*bg)
            bx, by = 16, pdf.get_y()
            pdf.cell(45, 6, "", fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.set_xy(bx, by)
            pdf.set_fill_color(*rgb)
            pdf.set_text_color(*C_WHITE)
            pdf.set_font("Helvetica", "B", 7)
            pdf.cell(20, 6, lbl[:10], fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.set_xy(bx + 20, by)
            pdf.set_fill_color(*bg)
            pdf.set_text_color(*C_DARK)
            pdf.set_font("Helvetica", "", 7.5)
            pdf.cell(25, 6, "", fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.cell(28, 6, str(cnt), fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.cell(30, 6, f"{pct*100:.1f}%", fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
            bx2, by2 = pdf.get_x(), pdf.get_y()
            pdf.cell(75, 6, "", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            bw = max(1, int(71 * pct))
            pdf.set_fill_color(*rgb)
            pdf.rect(bx2 + 1, by2 + 1.5, bw, 3, style="F")

        if stats.get("top_objs"):
            pdf.ln(4)
            sh("2b. Top Detected Object Types")
            cols = ["#", "Object / Waste Type", "Count", "Share", "Frequency"]
            ws   = [10, 60, 22, 26, 60]
            thead(cols, ws)
            top_n = stats["top_objs"][0][1] if stats["top_objs"] else 1
            for i, (name, cnt) in enumerate(stats["top_objs"]):
                pct = cnt / (stats["total_detections"] or 1)
                bg  = C_LGREY if i % 2 == 0 else C_WHITE
                pdf.set_fill_color(*bg)
                pdf.set_font("Helvetica", "", 7.5)
                for v, w in zip([str(i+1), name, str(cnt), f"{pct*100:.1f}%"], [10, 60, 22, 26]):
                    pdf.cell(w, 6, v, fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
                bx3, by3 = pdf.get_x(), pdf.get_y()
                pdf.cell(60, 6, "", fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                bw = max(1, int(56 * cnt / top_n))
                pdf.set_fill_color(*C_BLUE)
                pdf.rect(bx3 + 1, by3 + 1.5, bw, 3, style="F")

        # ══════════════════════════════════════════════════════════════════════
        # HOTSPOT CLUSTERS
        # ══════════════════════════════════════════════════════════════════════
        if clusters:
            new_page("Hotspot Clusters")
            sh("5. Hotspot Clusters")
            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_text_color(*C_GREY)
            pdf.cell(0, 5,
                     f"{len(clusters)} cluster(s) identified within {cluster_radius_m}m radius.",
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
            pdf.set_text_color(*C_DARK)
            cols = ["#", "Points", "Max Sev", "Avg Sev", "Emergency?",
                    "Centre Lat", "Centre Lon", "Observation IDs"]
            ws   = [10, 13, 14, 14, 18, 22, 22, 65]
            thead(cols, ws)
            for i, c in enumerate(clusters):
                ids_s = ", ".join(c["ids"][:4])
                if len(c["ids"]) > 4:
                    ids_s += f" +{len(c['ids'])-4}"
                trow([f"#{i+1}", str(c["count"]), str(c["max_sev"]),
                      str(c.get("avg_sev", "?")), "YES" if c["has_em"] else "No",
                      f"{c['center_lat']:.4f}", f"{c['center_lon']:.4f}", ids_s],
                     ws, alt=(i % 2 == 0))

        # ══════════════════════════════════════════════════════════════════════
        # ACTIONABLE TASK LIST
        # ══════════════════════════════════════════════════════════════════════
        new_page("Actionable Task List")
        sh("6. Actionable Task List")
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(*C_GREY)
        pdf.cell(0, 5,
                 safe(f"All {len(sorted_records)} sites sorted by priority. "
                      "Tick checkbox once cleanup is complete."),
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        em_cnt = len([r for r in sorted_records if r["_emergency"]])
        cl_cnt = len([r for r in sorted_records if r.get("_is_clean_frame")])
        if em_cnt:
            pdf.set_text_color(*C_RED)
            pdf.set_font("Helvetica", "I", 7.5)
            pdf.cell(0, 4, safe(f"  {em_cnt} row(s) in red = Emergency"),
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if cl_cnt:
            pdf.set_text_color(*C_GREEN)
            pdf.set_font("Helvetica", "I", 7.5)
            pdf.cell(0, 4, safe(f"  {cl_cnt} row(s) in light green = Clean frame"),
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)
        pdf.set_text_color(*C_DARK)

        cols = ["#", "ID", "Sev", "Level", "Caption", "Objects", "GPS", "Done"]
        ws   = [8, 26, 12, 22, 42, 34, 24, 10]
        row_h = 8

        def task_thead():
            thead(cols, ws)

        def task_row(i, r):
            is_em  = r["_emergency"]
            is_cl  = r.get("_is_clean_frame", False)
            # For clean frames, show green badge regardless of _cls label
            display_label = "CLEAN" if is_cl else r["_cls"]["label"]
            rgb = C_GREEN if is_cl else SEV_COLORS.get(r["_cls"]["label"], (100, 100, 100))

            if is_em:
                row_bg = (255, 228, 228)
            elif is_cl:
                row_bg = (232, 245, 233)
            else:
                row_bg = C_LGREY if i % 2 == 0 else C_WHITE

            objs = ", ".join(r["_objs"][:2]) if r["_objs"] else "None"
            loc  = f"{r['_lat']:.4f},{r['_lon']:.4f}" if r["_has_loc"] else "N/A"
            cap  = safe((r["_caption"] or "N/A")[:38])
            vals = [str(i+1), safe(r["_id"]), f"{r['_score']}/10",
                    safe(display_label), cap, safe(objs[:28]), loc, ""]

            pdf.set_fill_color(*row_bg)
            pdf.set_font("Helvetica", "", 7)
            for j, (v, w) in enumerate(zip(vals, ws)):
                bx, by = pdf.get_x(), pdf.get_y()
                if j == 3:   # level badge
                    pdf.cell(w, row_h, "", fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
                    pdf.set_xy(bx, by)
                    pdf.set_fill_color(*rgb)
                    pdf.set_text_color(*C_WHITE)
                    pdf.set_font("Helvetica", "B", 6.5)
                    pdf.cell(w, row_h, v[:12], fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
                    pdf.set_text_color(*C_DARK)
                    pdf.set_font("Helvetica", "", 7)
                    pdf.set_fill_color(*row_bg)
                elif j == len(vals) - 1:   # checkbox
                    pdf.cell(w, row_h, "", fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
                    box_size = 4.5
                    cx = bx + (w - box_size) / 2
                    cy = by + (row_h - box_size) / 2
                    pdf.set_draw_color(*C_DARK)
                    pdf.rect(cx, cy, box_size, box_size, style="D")
                else:
                    pdf.cell(w, row_h, v, fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.ln(row_h)

        task_thead()
        for i, r in enumerate(sorted_records):
            if pdf.will_page_break(row_h + 2):
                new_page("Actionable Task List (cont.)")
                task_thead()
            task_row(i, r)

        # ══════════════════════════════════════════════════════════════════════
        # DETAILED OBSERVATION RECORDS (Section 7 — NEW)
        # ══════════════════════════════════════════════════════════════════════
        new_page("Detailed Observation Records")
        sh("7. Detailed Observation Records")
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(*C_GREY)
        pdf.cell(0, 5,
                 safe(f"Per-image breakdown with Qwen-generated summaries. "
                      f"{cl_cnt} clean frame(s) shown in green."),
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)
        pdf.set_text_color(*C_DARK)

        cols_obs = ["#", "ID", "Sev", "Level", "Caption", "Summary / Analysis", "Objects", "GPS"]
        ws_obs   = [8, 24, 12, 20, 32, 46, 28, 30]

        def obs_thead():
            thead(cols_obs, ws_obs)

        obs_thead()
        for i, r in enumerate(sorted_records):
            if pdf.will_page_break(10):
                new_page("Detailed Observation Records (cont.)")
                obs_thead()

            is_em  = r["_emergency"]
            is_cl  = r.get("_is_clean_frame", False)
            display_label = "CLEAN" if is_cl else r["_cls"]["label"]
            rgb    = C_GREEN if is_cl else SEV_COLORS.get(r["_cls"]["label"], (100, 100, 100))

            if is_em:
                row_bg = (255, 228, 228)
            elif is_cl:
                row_bg = (232, 245, 233)
            else:
                row_bg = C_LGREY if i % 2 == 0 else C_WHITE

            # For clean frames, show [Clean frame] instead of hallucinated summary
            raw_summary = r.get("_summary_clean") or ""
            if is_cl:
                summary_text = safe("[Clean frame] " + (r["_caption"] or "")[:40])
            else:
                summary_text = safe(raw_summary[:55])

            objs = ", ".join(r["_objs"][:3]) if r["_objs"] else "None"
            loc  = f"{r['_lat']:.4f},{r['_lon']:.4f}" if r["_has_loc"] else "N/A"
            cap  = safe((r["_caption"] or "")[:28])

            vals_obs = [str(i+1), safe(r["_id"]), f"{r['_score']}/10",
                        safe(display_label), cap, summary_text,
                        safe(objs[:26]), loc]

            pdf.set_fill_color(*row_bg)
            pdf.set_font("Helvetica", "", 7)
            for j, (v, w) in enumerate(zip(vals_obs, ws_obs)):
                bx, by = pdf.get_x(), pdf.get_y()
                if j == 3:
                    pdf.cell(w, 7, "", fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
                    pdf.set_xy(bx, by)
                    pdf.set_fill_color(*rgb)
                    pdf.set_text_color(*C_WHITE)
                    pdf.set_font("Helvetica", "B", 6.5)
                    pdf.cell(w, 7, v[:12], fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
                    pdf.set_text_color(*C_DARK)
                    pdf.set_font("Helvetica", "", 7)
                    pdf.set_fill_color(*row_bg)
                else:
                    pdf.cell(w, 7, v, fill=True, new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.ln(7)

        # ══════════════════════════════════════════════════════════════════════
        # DAILY TREND
        # ══════════════════════════════════════════════════════════════════════
        if stats.get("daily"):
            new_page("Daily Waste Trend")
            sh("8. Daily Waste Trend")
            cols_dt = ["Date", "Scans", "Avg Severity", "Activity Bar"]
            ws_dt   = [50, 22, 35, 71]
            thead(cols_dt, ws_dt)
            max_c = max(d["count"] for d in stats["daily"]) or 1
            for i, d in enumerate(stats["daily"]):
                sev = d["avg_sev"]
                col = C_RED if sev >= 7 else (C_ORANGE if sev >= 4 else C_GREEN)
                bg  = C_LGREY if i % 2 == 0 else C_WHITE
                pdf.set_fill_color(*bg)
                pdf.set_font("Helvetica", "", 7.5)

                # Date
                pdf.cell(ws_dt[0], 6, safe(d["day"]), fill=True,
                         new_x=XPos.RIGHT, new_y=YPos.TOP)
                # Scans
                pdf.cell(ws_dt[1], 6, str(d["count"]), fill=True,
                         new_x=XPos.RIGHT, new_y=YPos.TOP)
                # Avg severity (coloured text)
                pdf.set_text_color(*col)
                pdf.cell(ws_dt[2], 6, str(sev), fill=True,
                         new_x=XPos.RIGHT, new_y=YPos.TOP)
                pdf.set_text_color(*C_DARK)
                # Activity bar — capture position BEFORE drawing the background cell
                bx5, by5 = pdf.get_x(), pdf.get_y()
                pdf.set_fill_color(*bg)
                pdf.cell(ws_dt[3], 6, "", fill=True,
                         new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                # Draw the coloured bar OVER the background cell
                bw = max(3, int((ws_dt[3] - 4) * d["count"] / max_c))
                pdf.set_fill_color(*col)
                pdf.rect(bx5 + 2, by5 + 1.5, bw, 3, style="F")
                pdf.set_fill_color(*bg)

        pdf.output(str(pdf_path))
        return True

    except Exception as ex:
        import traceback
        print(f"  [!] PDF error: {ex}")
        traceback.print_exc()
        return False
    