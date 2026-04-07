"""
app.py
======
Context-Aware Drone Surveillance AI
B.Tech CS Thesis — IIT Kharagpur

Pipeline:
  1. BLIP (fine-tuned LoRA)  → scene caption
  2. Hybrid RAG (ChromaDB)   → semantic + temporal + spatial retrieval
  3. Qwen 2.5-1.5B GGUF      → structured JSON extraction
  4. Safety / grounding layer → deterministic hallucination override
  5. Storage                  → ChromaDB + surveillance_data.json + HTML/PDF report

IMPORTANT — how the model was actually trained (from the notebooks):
  • BLIP was trained WITHOUT any anchor/prefix text.
    processor(images=image, text=caption, ...)  — no "an aerial drone view of"
    Inference must match: processor(images=image, return_tensors="pt")

  • Qwen was fine-tuned using the token pair:
        <|user|>\n{prompt}\n<|assistant|>\n{json}
    NOT the ChatML <|im_start|> format.
    The training prompt schema had exactly 4 fields:
        objects_detected, caption, severity_score, Emergency situation

  • The GGUF is a post-training quantisation of that fine-tuned model.
    The GGUF prompt MUST match the fine-tuning prompt format exactly.

Run:
    streamlit run app.py
"""

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import gc
import json
import logging
import math
import os
import random
import re
import threading
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Third-party
# ---------------------------------------------------------------------------
import streamlit as st
import torch
from PIL import Image

from transformers import BlipForConditionalGeneration, BlipProcessor
from peft import PeftModel
from llama_cpp import Llama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CPU optimisation
# Use half the logical cores to avoid OS freeze from context-switch overhead
# ---------------------------------------------------------------------------
_PHYSICAL_CORES = max(1, (os.cpu_count() or 2) // 2)
torch.set_num_threads(_PHYSICAL_CORES)

os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"]  = "1"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR     = Path(__file__).resolve().parent
BLIP_BASE    = "Salesforce/blip-image-captioning-base"
BLIP_ADAPTER = BASE_DIR / "model" / "Blip_model"
QWEN_GGUF    = BASE_DIR / "model" / "qwen_waste_Q5_K_M.gguf"
EMBED_MODEL  = "BAAI/bge-small-en-v1.5"
CHROMA_DIR   = str(BASE_DIR / "rag_scene_memory")
DATASET_FILE = BASE_DIR / "surveillance_data.json"

# ---------------------------------------------------------------------------
# RAG weights & decay constants
# ---------------------------------------------------------------------------
SIMILARITY_WEIGHT        = 0.45
TIME_WEIGHT              = 0.35
DISTANCE_WEIGHT          = 0.20
TIME_DECAY_SECONDS       = 30 * 60   # 30 min half-life
DISTANCE_DECAY_METRES    = 500.0     # 500 m half-life
MAX_RETRIEVAL_CANDIDATES = 20
FINAL_CONTEXT_ITEMS      = 5

DEVICE = "cpu"

# ---------------------------------------------------------------------------
# Safety layer — two-tier hazard vocabulary
#
# Instead of a single flat keyword list (which blinds the drone to any hazard
# not explicitly pre-typed), we use two tiers:
#
#   TIER 1 — waste / pollution (original domain)
#   TIER 2 — general environmental hazards (chemical spills, vehicles,
#             scrap metal, flooding, fire, structural damage, etc.)
#
# The safety layer no longer erases detections for tier-2 hazards; it only
# suppresses scores when NEITHER tier has any match (i.e. a genuinely clean
# frame like an empty road or a building roof).
# ---------------------------------------------------------------------------
_HAZARD_TIER1: frozenset = frozenset({
    # Waste & pollution
    "garbage", "waste", "trash", "litter", "debris", "rubbish",
    "dump", "dumping", "pile", "plastic", "sewage", "pollut",
    "disposal", "landfill", "scattered", "discarded", "refuse",
    "contamina", "effluent", "sludge", "compost",
})

_HAZARD_TIER2: frozenset = frozenset({
    # Chemical / industrial hazards
    "chemical", "spill", "leak", "hazmat", "toxic", "oil", "fuel",
    "smoke", "fire", "flame", "burn", "ash",
    # Structural / vehicular hazards
    "abandoned", "wreck", "vehicle", "car", "truck", "scrap", "metal",
    "rubble", "collapse", "broken", "damaged", "flooded", "flood",
    "stagnant", "water", "overflow", "blocked", "obstruct",
    # General environmental threat words
    "illegal", "encroach", "hazard", "danger", "emergency",
})

_file_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Streamlit page config — must be the first st.* call
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Context-Aware Drone Surveillance", layout="wide")


# ===========================================================================
# UTILITIES
# ===========================================================================

def random_location():
    return [
        round(random.uniform(22.310, 22.330), 6),
        round(random.uniform(87.300, 87.325), 6),
    ]


def parse_timestamp(ts):
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")


def haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (WGS-84)."""
    R = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a  = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def temporal_score(current, past):
    dt = max((current - past).total_seconds(), 0.0)
    return math.exp(-dt / TIME_DECAY_SECONDS)


def spatial_score(cur, past):
    return math.exp(-haversine(cur[0], cur[1], past[0], past[1]) / DISTANCE_DECAY_METRES)


def clamp_int(val, lo, hi, default):
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def text_contains_hazard(text):
    """True if ANY tier-1 or tier-2 hazard keyword appears in the text."""
    lower = str(text).lower()
    return any(kw in lower for kw in _HAZARD_TIER1) or any(kw in lower for kw in _HAZARD_TIER2)


def text_contains_waste(text):
    """True if a tier-1 waste/pollution keyword appears (used for severity indicator)."""
    lower = str(text).lower()
    return any(kw in lower for kw in _HAZARD_TIER1)


# ===========================================================================
# JSON PERSISTENCE — thread-safe, crash-safe (write-tmp then rename)
# ===========================================================================

def load_history_json():
    if not DATASET_FILE.exists():
        return []
    try:
        with open(DATASET_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError) as exc:
        logger.error("Cannot read %s: %s", DATASET_FILE.name, exc)
        return []


def append_to_json_file(record):
    with _file_lock:
        data = load_history_json()
        data.append(record)
        tmp = DATASET_FILE.with_suffix(".tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
            tmp.replace(DATASET_FILE)   # atomic on POSIX
        except OSError as exc:
            logger.error("Failed to persist record: %s", exc)
            if tmp.exists():
                tmp.unlink()


# ===========================================================================
# OPTIONAL REPORT GENERATOR
# ===========================================================================

try:
    from generate_report import generate as _generate_report  # type: ignore
    _REPORT_AVAILABLE = True
except Exception:
    _REPORT_AVAILABLE = False


def generate_report_now():
    if not _REPORT_AVAILABLE:
        return False, "generate_report.py not found or failed to import."
    if not DATASET_FILE.exists():
        return False, "surveillance_data.json not found."
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out   = BASE_DIR / f"waste_report_{stamp}.html"
    try:
        _generate_report(input_path=DATASET_FILE, output_path=out, make_pdf=True)
        return True, out.name
    except Exception as exc:
        logger.exception("Report generation failed")
        return False, str(exc)


# ===========================================================================
# MODEL LOADING — cached once per Streamlit process
# ===========================================================================

@st.cache_resource(show_spinner="Loading models - please wait...")
def load_resources():
    """
    Load BLIP base + LoRA adapter, Qwen GGUF, BGE embeddings, ChromaDB.

    LoRA loading notes
    ------------------
    The BLIP adapter was saved from a GPU (8-bit BnB) training run.
    On CPU inference we load the base model in full fp32 first, then
    wrap it with PeftModel. The device_map={"": "cpu"} on
    PeftModel.from_pretrained keeps every adapter tensor in RAM.
    """
    # BLIP
    logger.info("Loading BLIP base...")
    if not BLIP_ADAPTER.exists():
        raise FileNotFoundError(f"BLIP adapter not found: {BLIP_ADAPTER}")

    processor = BlipProcessor.from_pretrained(BLIP_BASE, local_files_only=True)

    base_blip = BlipForConditionalGeneration.from_pretrained(
        BLIP_BASE,
        local_files_only=True,
    )

    logger.info("Applying BLIP LoRA adapter...")
    blip_model = PeftModel.from_pretrained(
        base_blip,
        str(BLIP_ADAPTER),
        local_files_only=True,
        device_map={"": DEVICE},    # force all adapter weights into CPU RAM
    )
    blip_model.eval()
    logger.info("BLIP ready.")

    # Qwen GGUF
    if not QWEN_GGUF.exists():
        raise FileNotFoundError(f"GGUF not found: {QWEN_GGUF}")

    logger.info("Loading Qwen GGUF...")
    llm = Llama(
        model_path=str(QWEN_GGUF),
        n_ctx=2048,
        n_threads=_PHYSICAL_CORES,
        n_batch=512,
        n_gpu_layers=0,         # strict CPU
        verbose=False,
    )
    logger.info("Qwen ready.")

    # Embeddings
    logger.info("Loading BGE embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )

    # ChromaDB
    Path(CHROMA_DIR).mkdir(parents=True, exist_ok=True)
    db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    logger.info("ChromaDB ready - %d memories.", db._collection.count())

    return processor, blip_model, llm, db


# ===========================================================================
# STEP 1 — BLIP CAPTION
#
# The BLIP model was trained with:
#   processor(images=image, text=caption, ...)
# where text=caption is the TARGET, NOT a prompt prefix.
# At inference there is no text prefix — only the image drives generation.
# We resize to 384x384 to match the training resolution.
# ===========================================================================

def generate_caption(image, processor, blip_model):
    inputs = processor(
        images=image,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        output = blip_model.generate(
            **inputs,
            max_new_tokens=60,
            num_beams=5,
            early_stopping=True,
            repetition_penalty=1.2,   # prevents "including X, including X, ..." loops
        )

    caption = processor.decode(output[0], skip_special_tokens=True).strip()
    logger.info("BLIP caption: %s", caption)
    return caption


# ===========================================================================
# STEP 2 — HYBRID RAG RETRIEVAL
# ===========================================================================

def build_history_context(db, caption, current_time, current_location):

    if db._collection.count() == 0:
        return "No history available.", []

    try:
        candidates = db.similarity_search_with_score(caption, k=MAX_RETRIEVAL_CANDIDATES)
    except Exception as exc:
        logger.error("ChromaDB search failed: %s", exc)
        return "Retrieval error.", []

    ranked = []
    for doc, raw_score in candidates:
        meta = doc.metadata
        try:
            past_time = parse_timestamp(meta["timestamp"])
            past_loc  = [float(meta["lat"]), float(meta["lon"])]

            # Chroma returns L2 distance (lower = more similar)
            sim   = 1.0 / (1.0 + float(raw_score))
            t_sc  = temporal_score(current_time, past_time)
            d_sc  = spatial_score(current_location, past_loc)
            score = (SIMILARITY_WEIGHT * sim
                     + TIME_WEIGHT     * t_sc
                     + DISTANCE_WEIGHT * d_sc)

            ranked.append({
                "doc":            doc,
                "final_score":    round(score, 4),
                "similarity":     round(sim,   4),
                "time_score":     round(t_sc,  4),
                "distance_score": round(d_sc,  4),
            })
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("Skipping bad metadata: %s", exc)

    ranked.sort(key=lambda x: x["final_score"], reverse=True)
    selected = ranked[:FINAL_CONTEXT_ITEMS]
    context  = "\n---\n".join(r["doc"].page_content for r in selected)
    return context, selected


# ===========================================================================
# STEP 3 — QWEN JSON EXTRACTION
#
# CRITICAL: the GGUF was quantised from a model fine-tuned with this exact
# prompt format (SLM.ipynb cell 6):
#
#   <|user|>
#   {system instruction + schema + scene}
#   <|assistant|>
#   {json}
#
# The training schema had exactly 4 output keys:
#   objects_detected, caption, severity_score, Emergency situation
#
# Using any other tags (<|im_start|>, <|system|>) or adding extra output
# keys will break the model because it was never trained on them.
# ===========================================================================

_QWEN_INSTRUCTION = """\
You are an AI system for drone waste monitoring and also Emergency situation monitoring.

Extract the following fields from the scene description:

- objects_detected
- caption
- severity_score (1-10)
- Emergency situation (0 or 10)

Return ONLY valid JSON.\
"""

_SCHEMA_EXAMPLE = """{
 "objects_detected": ["object1", "object2"],
 "caption": "short scene description",
 "severity_score": (1-10),
 "Emergency situation": (0-10)
}"""


def _build_qwen_prompt(caption, history_context):
    """
    Prompt format exactly matching SLM fine-tuning (cell 6):
        <|user|>\n{content}\n<|assistant|>\n
    """
    has_context = (
        history_context
        and history_context not in ("No history available.", "Retrieval error.")
    )
    context_block = (
        f"\nHistorical context from previous drone observations:\n{history_context}\n"
        if has_context else ""
    )

    user_body = (
        f"{_QWEN_INSTRUCTION}\n\n"
        f"Schema:\n{_SCHEMA_EXAMPLE}\n\n"
        f"{context_block}"
        f"Scene description:\n{caption}\n\n"
        f"JSON:\n"
    )

    return f"<|user|>\n{user_body}<|assistant|>\n"


def _safe_parse_json(raw):
    """
    Multi-attempt JSON extraction.
    Handles: clean output, markdown fences, preamble text,
             truncated output (attempts structural repair).
    """
    # Strip markdown fences
    cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()

    # Attempt 1: parse cleaned string directly
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt 2: extract first complete {...} block
    start = cleaned.find("{")
    end   = cleaned.rfind("}") + 1
    if 0 <= start < end:
        try:
            return json.loads(cleaned[start:end])
        except json.JSONDecodeError:
            pass

    # Attempt 3: model truncated before closing brace — try to repair
    if start != -1:
        fragment = cleaned[start:]
        opens  = fragment.count("{")
        closes = fragment.count("}")
        if opens > closes:
            repaired = fragment + "}" * (opens - closes)
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    logger.warning("All JSON parse attempts failed. Raw (200 chars): %.200s", raw)
    return {}


def _normalise_objects(raw):
    """Coerce any LLM output shape into a flat list of strings."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        s = str(raw).strip()
        return [s] if s else []
    result = []
    for item in raw:
        if isinstance(item, dict):
            val = next(iter(item.values()), "unknown")
            s   = str(val).strip()
        else:
            s = str(item).strip()
        if s:
            result.append(s)
    return result


def extract_json(caption, history_context, llm):
    """
    Call Qwen and parse the JSON response.

    Retry policy
    ------------
    We attempt up to MAX_EXTRACT_RETRIES=3 times with slightly raised
    temperature on each retry so the model doesn't repeat the same bad output.
    Each attempt is logged individually so you can debug per-image failures.

    Failure modes handled:
      • Empty string or pure whitespace  → retry
      • Partial JSON (truncated)         → _safe_parse_json repairs it
      • Model echoes the prompt          → _safe_parse_json strips and re-parses
      • All retries produce garbage      → safe defaults returned, image_id logged
    """
    MAX_EXTRACT_RETRIES = 3
    prompt = _build_qwen_prompt(caption, history_context)
    raw    = ""

    for attempt in range(1, MAX_EXTRACT_RETRIES + 1):
        # Raise temperature on retries so the model doesn't loop identically
        temp = 0.05 + (attempt - 1) * 0.15   # 0.05 → 0.20 → 0.35

        try:
            output = llm(
                prompt,
                max_tokens=200,
                temperature=temp,
                repeat_penalty=1.1,
                stop=["<|user|>", "<|endoftext|>", "\n\n\n"],
            )
            raw = output["choices"][0]["text"].strip()
        except Exception as exc:
            logger.error("[extract_json] attempt %d — Qwen inference exception: %s", attempt, exc)
            raw = ""

        if not raw:
            logger.warning(
                "[extract_json] attempt %d/%d — empty output for caption: %.80s",
                attempt, MAX_EXTRACT_RETRIES, caption,
            )
            continue

        parsed = _safe_parse_json(raw)

        # Check we got at least the critical fields with non-default values
        has_objects  = bool(parsed.get("objects_detected"))
        has_severity = int(parsed.get("severity_score", 1)) > 1
        has_caption  = bool(parsed.get("caption", "").strip())

        if parsed and (has_objects or has_severity or has_caption):
            logger.info(
                "[extract_json] attempt %d succeeded — objects=%s sev=%s",
                attempt,
                parsed.get("objects_detected"),
                parsed.get("severity_score"),
            )
            break

        logger.warning(
            "[extract_json] attempt %d/%d — parsed but all-default output."
            " Raw: %.120s",
            attempt, MAX_EXTRACT_RETRIES, raw,
        )
    else:
        # All retries exhausted — log the full last raw output for debugging
        logger.error(
            "[extract_json] ALL %d ATTEMPTS FAILED for caption: %.120s\n"
            "Last raw output: %s",
            MAX_EXTRACT_RETRIES, caption, raw,
        )
        parsed = {}

    # Normalise every field to its declared type regardless of retry outcome
    parsed["objects_detected"]    = _normalise_objects(parsed.get("objects_detected"))
    parsed["caption"]             = str(parsed.get("caption", caption)).strip() or caption
    parsed["severity_score"]      = clamp_int(parsed.get("severity_score",      1), 1, 10, 1)
    parsed["Emergency situation"] = clamp_int(parsed.get("Emergency situation", 0), 0, 10,  0)

    return parsed, raw


# ===========================================================================
# MISSION ANALYSIS
#
# Reads the ENTIRE surveillance_data.json produced during a flight session
# and asks Qwen to synthesise it into a plain-English operational report:
#   • what was found across all images
#   • the overall severity picture
#   • concrete recommended actions
#
# This is completely separate from per-image processing.  It runs once,
# on demand, against the accumulated dataset.
# ===========================================================================

def generate_mission_analysis(llm):
    """
    Read all stored scene records and produce a plain-English mission summary
    with actionable recommendations.  Returns (analysis_text, error_message).
    """
    records = load_history_json()
    if not records:
        return None, "No records found in surveillance_data.json — process some images first."

    # ── Build a compact digest of every scene ────────────────────────────────
    lines = []
    for i, r in enumerate(records, 1):
        loc      = r.get("location", ["?", "?"])
        objects  = ", ".join(r.get("objects_detected", [])) or "none"
        sev      = r.get("severity_score", "?")
        emerg    = r.get("Emergency situation", "?")
        caption  = r.get("caption", "")
        ts       = r.get("timestamp", "")
        lines.append(
            f"Scene {i}: [{ts}] lat={loc[0]} lon={loc[1]} | "
            f"caption='{caption}' | objects={objects} | "
            f"severity={sev}/10 | emergency={emerg}"
        )

    digest = "\n".join(lines)

    # ── Count statistics for the prompt ──────────────────────────────────────
    n_total     = len(records)
    n_emergency = sum(1 for r in records if int(r.get("Emergency situation", 0)) >= 1)
    max_sev     = max((int(r.get("severity_score", 1)) for r in records), default=1)
    avg_sev     = sum(int(r.get("severity_score", 1)) for r in records) / n_total
    all_objects = []
    for r in records:
        all_objects.extend(r.get("objects_detected", []))
    from collections import Counter
    top_objects = Counter(all_objects).most_common(5)
    top_str     = ", ".join(f"{o} ({c}x)" for o, c in top_objects) or "none"

    user_body = (
        "You are a Senior Drone Intelligence Analyst writing an operational debrief.\n\n"
        f"MISSION STATISTICS:\n"
        f"  Total scenes analysed : {n_total}\n"
        f"  Emergency flags       : {n_emergency}\n"
        f"  Maximum severity      : {max_sev}/10\n"
        f"  Average severity      : {avg_sev:.1f}/10\n"
        f"  Most common objects   : {top_str}\n\n"
        f"SCENE-BY-SCENE LOG:\n{digest}\n\n"
        "Write a clear operational debrief covering:\n"
        "1. OVERALL SITUATION — what the drone found across all locations.\n"
        "2. HOTSPOTS — which specific locations need immediate attention and why.\n"
        "3. RECOMMENDED ACTIONS — concrete steps (cleanup crews, inspections, alerts) "
        "ordered by priority.\n\n"
        "Write in plain English. No JSON. No bullet-point lists — use short paragraphs. "
        "Be specific about locations using the coordinates provided."
    )

    prompt = f"<|user|>\n{user_body}\n<|assistant|>\n"

    try:
        output = llm(
            prompt,
            max_tokens=400,
            temperature=0.4,
            repeat_penalty=1.1,
            stop=["<|user|>", "<|endoftext|>"],
        )
        analysis = output["choices"][0]["text"].strip()
    except Exception as exc:
        logger.error("Mission analysis inference error: %s", exc)
        return None, f"Qwen inference failed: {exc}"

    # Strip any JSON bleed-through
    analysis = re.sub(r"^\s*\{.*", "", analysis, flags=re.DOTALL).strip()
    if len(analysis) < 30:
        return None, "Model returned an empty or too-short analysis. Try again."

    return analysis, None


# ===========================================================================
# SUMMARY GENERATION
#
# A separate Qwen call that produces a free-text, context-aware summary.
# This uses the same <|user|> / <|assistant|> format as the fine-tuning but
# asks for a sentence, NOT JSON — so it never conflicts with the 4-field
# schema the model was trained to extract.
# ===========================================================================

def generate_summary(blip_caption, history_context, llm):
    """
    Generate a one-sentence contextual summary by asking Qwen to synthesise
    the current BLIP caption against retrieved historical observations.
    Uses a plain conversational prompt (no JSON schema) so the model responds
    in natural language rather than trying to fill a structured template.
    """
    has_context = (
        history_context
        and history_context not in ("No history available.", "Retrieval error.")
    )
    context_block = (
        f"Historical observations from this area:\n{history_context}\n\n"
        if has_context else ""
    )

    user_body = (
        "You are a Drone Intelligence Analyst.\n\n"
        f"{context_block}"
        f"Current drone observation:\n{blip_caption}\n\n"
        "Write a single sentence that summarises what this drone currently sees, "
        "noting any pattern or change compared to the historical context. "
        "Do not output JSON. Output only the summary sentence."
    )

    prompt = f"<|user|>\n{user_body}\n<|assistant|>\n"

    try:
        output = llm(
            prompt,
            max_tokens=80,
            temperature=0.3,
            repeat_penalty=1.1,
            stop=["<|user|>", "<|endoftext|>", "\n\n"],
        )
        summary = output["choices"][0]["text"].strip()
    except Exception as exc:
        logger.error("Summary generation error: %s", exc)
        summary = ""

    # Strip any accidental JSON leakage or prompt echo
    summary = re.sub(r"^\s*\{.*", "", summary, flags=re.DOTALL).strip()
    summary = re.sub(r"^(Summary:|Here is|Based on)[:\s]*", "", summary, flags=re.IGNORECASE).strip()

    # Minimum-length fallback: use the BLIP caption itself
    if len(summary) < 15:
        summary = blip_caption

    return summary


# ===========================================================================
# STEP 4 — SAFETY / GROUNDING LAYER
#
# If neither the extracted caption, the BLIP caption, nor the detected
# objects mention any waste keyword, scores are deterministically overridden.
# This prevents historical waste data inflating scores for clean frames.
# ===========================================================================

def apply_safety_grounding(extracted, blip_caption, summary):
    """
    Override scores AND the summary when the frame is genuinely clean.

    The summary is generated independently of extract_json, so it can
    hallucinate hazards even when the BLIP caption shows a clean scene.
    Passing summary in here ensures the safety layer can sanitise it too.

    Uses the two-tier hazard vocabulary so that novel hazards (chemical spills,
    abandoned vehicles, scrap metal, flooding, fire) are NOT falsely suppressed.

    Returns (extracted, summary) — both potentially corrected.
    """
    llm_caption_hazard  = text_contains_hazard(extracted.get("caption", ""))
    blip_caption_hazard = text_contains_hazard(blip_caption)
    objects_hazard      = any(
        text_contains_hazard(obj) for obj in extracted.get("objects_detected", [])
    )

    if not (llm_caption_hazard or blip_caption_hazard or objects_hazard):
        logger.info("Safety layer: clean frame detected — overriding scores and summary.")
        extracted["objects_detected"]    = []
        extracted["severity_score"]      = 1
        extracted["Emergency situation"] = 0
        # Replace any hallucinated summary with a factual clean-frame statement
        summary = f"[Clean frame] {blip_caption}"

    return extracted, summary


# ===========================================================================
# STEP 5 — CHROMADB STORAGE
# ===========================================================================

def _scene_to_memory_text(scene):
    objects = scene.get("objects_detected", [])
    objs_str = (
        ", ".join(str(o) for o in objects)
        if isinstance(objects, list) and objects
        else "none"
    )
    loc = scene["location"]
    return (
        f"At {scene['timestamp']} near [{loc[0]}, {loc[1]}], "
        f"{scene.get('summary', scene['caption'])}. "
        f"Caption: {scene['caption']}. "
        f"Objects: {objs_str}. "
        f"Severity: {scene['severity_score']}. "
        f"Emergency: {scene['Emergency situation']}."
    )


def store_scene(db, scene):
    """
    Store one scene as a ChromaDB document.
    Location stored as two scalar floats (lat, lon) — NOT as a list.
    ChromaDB metadata values must be scalar types.
    """
    memory_text = _scene_to_memory_text(scene)
    metadata = {
        "image_id":            scene["image_id"],
        "timestamp":           scene["timestamp"],
        "lat":                 float(scene["location"][0]),
        "lon":                 float(scene["location"][1]),
        "severity_score":      int(scene["severity_score"]),
        "Emergency situation": int(scene["Emergency situation"]),
        "caption":             scene["caption"],
        "summary":             scene.get("summary", scene["caption"]),
    }
    doc_id = f"{scene['image_id']}|{scene['timestamp']}"
    try:
        db.add_texts(texts=[memory_text], metadatas=[metadata], ids=[doc_id])
        logger.info("Stored scene id=%s", doc_id)
    except Exception as exc:
        logger.error("ChromaDB write failed: %s", exc)


# ===========================================================================
# STREAMLIT UI
# ===========================================================================

st.title("Context-Aware Drone Surveillance AI")
st.caption("CPU-only · BLIP + Qwen 2.5 1.5B GGUF + ChromaDB")

# Load (cached)
try:
    processor, blip_model, llm, db = load_resources()
except FileNotFoundError as exc:
    st.error(f"Missing model file — check the `model/` folder:\n{exc}")
    st.stop()
except Exception as exc:
    st.error(f"Model loading failed:\n{exc}")
    st.stop()

# Sidebar
with st.sidebar:
    st.subheader("System Status")
    st.metric("Stored memories", db._collection.count())
    st.caption(f"CPU threads: {_PHYSICAL_CORES}  (os.cpu_count // 2)")

    st.divider()

    if st.button("Clear all memories", use_container_width=True):
        try:
            if db._collection.count() > 0:
                ids = db._collection.get().get("ids", [])
                if ids:
                    db._collection.delete(ids=ids)
            if DATASET_FILE.exists():
                DATASET_FILE.unlink()
            st.cache_resource.clear()
            gc.collect()
            st.success("Memory cleared — please reload the page.")
        except Exception as exc:
            st.error(f"Clear failed: {exc}")

    if st.button("Generate HTML/PDF Report", use_container_width=True):
        ok, msg = generate_report_now()
        (st.success if ok else st.error)(msg)

    st.divider()
    st.caption("Quick access")
    if st.button("Mission Analysis", use_container_width=True):
        # Scroll hint — actual button is in the main panel
        st.info("Scroll down to the Mission Analysis section and click Generate.")

# Input widgets
uploaded = st.file_uploader(
    "Upload drone image",
    type=["jpg", "jpeg", "png", "webp"],
)

col_ts, col_loc = st.columns([2, 1])
with col_ts:
    manual_ts = st.text_input(
        "Timestamp (YYYY-MM-DD HH:MM:SS)",
        value=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )
with col_loc:
    use_random_loc = st.checkbox("Random Kharagpur location", value=True)

if not use_random_loc:
    c1, c2 = st.columns(2)
    with c1:
        lat_in = st.number_input("Latitude",  value=22.320000, format="%.6f")
    with c2:
        lon_in = st.number_input("Longitude", value=87.315000, format="%.6f")

# Process image
if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception as exc:
        st.error(f"Cannot open image: {exc}")
        st.stop()

    st.image(image, caption=uploaded.name, width=500)

    if st.button("Process Image", type="primary"):

        # Timestamp
        try:
            current_time  = parse_timestamp(manual_ts)
            timestamp_str = manual_ts
        except ValueError:
            current_time  = datetime.now()
            timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
            st.warning("Invalid timestamp format — using current time.")

        # Location
        current_location = (
            random_location() if use_random_loc
            else [round(lat_in, 6), round(lon_in, 6)]
        )

        # Step 1: BLIP
        with st.spinner("Step 1 / 4 — BLIP captioning..."):
            blip_caption = generate_caption(image, processor, blip_model)

        # Step 2: RAG
        with st.spinner("Step 2 / 4 — Hybrid RAG retrieval..."):
            history_context, ranked_items = build_history_context(
                db, blip_caption, current_time, current_location
            )

        # Step 3: Qwen
        with st.spinner("Step 3 / 4 — Qwen JSON extraction + summary..."):
            extracted, raw_output = extract_json(blip_caption, history_context, llm)
            summary = generate_summary(blip_caption, history_context, llm)

        # Step 4: Safety + persist
        with st.spinner("Step 4 / 4 — Safety grounding + storage..."):
            # extracted, summary = apply_safety_grounding(extracted, blip_caption, summary)

            scene = {
                "image_id":            uploaded.name,
                "timestamp":           timestamp_str,
                "location":            current_location,
                "objects_detected":    extracted["objects_detected"],
                "caption":             extracted["caption"],
                "summary":             summary,
                "severity_score":      extracted["severity_score"],
                "Emergency situation": extracted["Emergency situation"],
            }

            store_scene(db, scene)
            append_to_json_file(scene)

        st.success("Scene processed and stored.")

        # Results display
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("BLIP Caption")
            st.info(blip_caption)

            st.subheader("Scene Record (JSON)")
            st.json(scene)

        with col2:
            st.subheader("Retrieved Context")
            if history_context not in ("No history available.", "Retrieval error.", ""):
                st.text_area(
                    label="context",
                    value=history_context,
                    height=220,
                    label_visibility="collapsed",
                )
            else:
                st.caption("No relevant history found.")

            if ranked_items:
                st.subheader("Retrieval Ranking")
                st.dataframe(
                    [
                        {
                            "rank":           i,
                            "final_score":    r["final_score"],
                            "similarity":     r["similarity"],
                            "time_score":     r["time_score"],
                            "distance_score": r["distance_score"],
                            "preview":        r["doc"].page_content[:100] + "...",
                        }
                        for i, r in enumerate(ranked_items, 1)
                    ],
                    use_container_width=True,
                )

            # Visual severity indicator
            sev = extracted["severity_score"]
            if not (text_contains_waste(blip_caption) or extracted["objects_detected"]):
                st.success("Clean frame — scores set to baseline.")
            elif sev >= 7:
                st.error(f"Severity: {sev}/10")
            elif sev >= 4:
                st.warning(f"Severity: {sev}/10")
            else:
                st.info(f"Severity: {sev}/10")

        with st.expander("Raw Qwen output"):
            st.code(
                raw_output if raw_output else "(empty — model returned nothing)",
                language="json",
            )

        with st.expander("Prompt sent to Qwen"):
            st.code(_build_qwen_prompt(blip_caption, history_context), language="text")


# ===========================================================================
# MISSION ANALYSIS UI
# Whole-session synthesis — reads every stored record and produces a
# plain-English operational debrief with recommended actions.
# ===========================================================================

st.divider()
st.subheader("Mission Analysis")
st.caption(
    "Synthesises ALL processed images into an operational debrief. "
    "Run this after processing your full flight batch."
)

_n_records = len(load_history_json())
st.write(f"Records in dataset: **{_n_records}**")

if st.button("Generate Mission Analysis", key="mission_btn", type="primary"):
    if _n_records == 0:
        st.warning("No records yet — process some images first.")
    else:
        with st.spinner(f"Analysing {_n_records} scenes across the mission..."):
            analysis_text, error_msg = generate_mission_analysis(llm)

        if error_msg:
            st.error(error_msg)
        else:
            st.success("Mission analysis complete.")

            # ── Statistics banner ─────────────────────────────────────────
            records   = load_history_json()
            n_emerg   = sum(1 for r in records if int(r.get("Emergency situation", 0)) >= 1)
            max_sev   = max((int(r.get("severity_score", 1)) for r in records), default=1)
            avg_sev   = sum(int(r.get("severity_score", 1)) for r in records) / len(records)

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Total scenes",      len(records))
            mc2.metric("Emergency flags",   n_emerg)
            mc3.metric("Max severity",      f"{max_sev}/10")
            mc4.metric("Avg severity",      f"{avg_sev:.1f}/10")

            # ── Analysis text ─────────────────────────────────────────────
            st.subheader("Operational Debrief")
            st.info(analysis_text)

            # ── Scene table ───────────────────────────────────────────────
            with st.expander("All scene records"):
                st.dataframe(
                    [
                        {
                            "image":     r.get("image_id", ""),
                            "time":      r.get("timestamp", ""),
                            "lat":       r.get("location", [None, None])[0],
                            "lon":       r.get("location", [None, None])[1],
                            "objects":   ", ".join(r.get("objects_detected", [])) or "—",
                            "severity":  r.get("severity_score", 1),
                            "emergency": r.get("Emergency situation", 0),
                            "caption":   r.get("caption", ""),
                        }
                        for r in records
                    ],
                    use_container_width=True,
                )


# ===========================================================================
# CONVERSATIONAL Q&A
#
# Completely separate from extract_json. This function asks Qwen to reason
# over retrieved history and answer a natural-language question in plain text.
# Routing the Q&A through the 4-field JSON extraction prompt would cause the
# model to squeeze an analytical answer into {"objects_detected": [], ...}.
# ===========================================================================

st.divider()
st.subheader("Context-Aware Question Answering")

query = st.text_input(
    "Ask a question about the observed scenes",
    placeholder="E.g.: Why is garbage accumulating near the eastern sector?",
    key="qa_query",
)

if st.button("Ask", key="qa_btn") and query.strip():
    if db._collection.count() == 0:
        st.warning("No scene memories stored yet — process some images first.")
    else:
        with st.spinner("Retrieving context and reasoning..."):
            # Use the geographic centre of the IIT Kharagpur campus as the
            # reference point for Q&A queries. Passing random_location() here
            # would apply a random 20% spatial penalty to every retrieved memory,
            # potentially burying the most relevant observations behind an
            # arbitrary distance score from the wrong side of campus.
            _KGP_CENTRE = [22.3175, 87.3115]
            ctx, ranked = build_history_context(
                db, query, datetime.now(), _KGP_CENTRE
            )

            # Build a conversational prompt — same <|user|>/<|assistant|> tags
            # as fine-tuning, but NO JSON schema so the model answers in prose.
            has_ctx = ctx and ctx not in ("No history available.", "Retrieval error.")
            ctx_block = (
                f"Relevant drone observations from this area:\n{ctx}\n\n"
                if has_ctx else ""
            )
            qa_user_body = (
                "You are a Drone Intelligence Analyst. "
                "Answer the operator's question using the drone observation data below.\n\n"
                f"{ctx_block}"
                f"Operator question: {query}\n\n"
                "Provide a clear, concise answer in 2-3 sentences. "
                "Do not output JSON."
            )
            qa_prompt = f"<|user|>\n{qa_user_body}\n<|assistant|>\n"

            try:
                qa_output = llm(
                    qa_prompt,
                    max_tokens=150,
                    temperature=0.4,
                    repeat_penalty=1.1,
                    stop=["<|user|>", "<|endoftext|>"],
                )
                answer_text = qa_output["choices"][0]["text"].strip()
            except Exception as exc:
                logger.error("Q&A inference error: %s", exc)
                answer_text = "Could not generate an answer. Please try again."

            # Strip any accidental JSON bleed-through
            answer_text = re.sub(r"^\s*\{.*", "", answer_text, flags=re.DOTALL).strip()
            if not answer_text:
                answer_text = "The model returned an empty response. Try rephrasing the question."

        st.subheader("Retrieved Context")
        st.write(ctx if has_ctx else "No relevant history found.")

        st.subheader("Answer")
        st.info(answer_text)

        with st.expander("Raw model output"):
            st.code(answer_text, language="text")
