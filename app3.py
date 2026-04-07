"""
app.py
======
Context-aware Drone Surveillance System

Pipeline:
1. Upload image
2. Fine-tuned BLIP adapter generates scene caption
3. Retrieve relevant past scene memories from ChromaDB using:
      - semantic similarity
      - temporal recency
      - spatial proximity
4. Fine-tuned Qwen SLM reasons over:
      - current caption
      - retrieved history
5. Output structured JSON with:
      - objects_detected
      - caption
      - summary
      - severity_score
      - Emergency situation
6. Store new memory into ChromaDB
7. Persist all scene records into surveillance_data.json
8. Generate HTML/PDF report on demand

Requirements:
pip install streamlit torch transformers peft pillow tqdm \
            chromadb langchain-chroma langchain-huggingface \
            sentence-transformers weasyprint

Run:
streamlit run app.py
"""

import os
import gc
import re
import json
import math
import random
from pathlib import Path
from datetime import datetime, timedelta

import streamlit as st
import torch
from PIL import Image

import torch

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel

import threading

from llama_cpp import Llama

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

os.environ["TRANSFORMERS_OFFLINE"] = "1"
torch.set_num_threads(os.cpu_count())

file_lock = threading.Lock()   



# =========================================================
# CONFIG
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

BLIP_BASE = "Salesforce/blip-image-captioning-base"
QWEN_BASE = "Qwen/Qwen2.5-1.5B-Instruct"

BLIP_ADAPTER = BASE_DIR / "model" / "Blip_model"
QWEN_GGUF = BASE_DIR / "model" / "qwen_waste_Q5_K_M.gguf"

CHROMA_DIR = str(BASE_DIR / "rag_scene_memory")
DATASET_FILE = BASE_DIR / "surveillance_data.json"

SIMILARITY_WEIGHT = 0.45
TIME_WEIGHT = 0.35
DISTANCE_WEIGHT = 0.20

TIME_DECAY_SECONDS = 30 * 60      # 30 minutes
DISTANCE_DECAY_METERS = 500.0     # 500m
MAX_RETRIEVAL_CANDIDATES = 20
FINAL_CONTEXT_ITEMS = 5

DEVICE = "cpu"

st.set_page_config(page_title="Context-Aware Drone Surveillance", layout="wide")


# =========================================================
# UTILITIES
# =========================================================

def random_location():
    lat = random.uniform(22.310, 22.330)
    lon = random.uniform(87.300, 87.325)
    return [round(lat, 6), round(lon, 6)]


def random_timestamp(start=None, end=None):
    if start is None:
        start = datetime(2026, 3, 1)
    if end is None:
        end = datetime(2026, 3, 10)

    delta = end - start
    seconds = random.randint(0, int(delta.total_seconds()))
    ts = start + timedelta(seconds=seconds)
    return ts.strftime("%Y-%m-%d %H:%M:%S")


def parse_timestamp(ts: str) -> datetime:
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")


def haversine(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)

    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def time_score(current_time: datetime, past_time: datetime) -> float:
    dt = max((current_time - past_time).total_seconds(), 0.0)
    return math.exp(-dt / TIME_DECAY_SECONDS)


def distance_score(current_location, past_location) -> float:
    d = haversine(current_location[0], current_location[1], past_location[0], past_location[1])
    return math.exp(-d / DISTANCE_DECAY_METERS)


def clamp_int(val, lo, hi, default):
    try:
        v = int(val)
        return max(lo, min(hi, v))
    except Exception:
        return default


# =========================================================
# LOAD / SAVE DATASET
# =========================================================

def load_history_json():
    if not DATASET_FILE.exists():
        return []
    with open(DATASET_FILE, "r", encoding="utf-8") as f:
        return json.load(f)
    
def append_to_json_file(new_record):

    # If file doesn't exist → create
    if not DATASET_FILE.exists():
        with open(DATASET_FILE, "w", encoding="utf-8") as f:
            json.dump([new_record], f, indent=2, ensure_ascii=False)
        return

    # Load existing safely
    try:
        with open(DATASET_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
    except:
        data = []

    # Append new record
    data.append(new_record)

    # Write back safely
    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)



def save_history_json(history):
    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


# =========================================================
# REPORT GENERATOR IMPORT
# =========================================================

try:
    from generate_report import generate as create_report
    REPORT_AVAILABLE = True
except Exception:
    REPORT_AVAILABLE = False


# =========================================================
# MODEL + DB LOADING
# =========================================================

@st.cache_resource
def load_resources():

# =====================
    # BLIP MODEL
    # =====================
    device = "cpu"

    print("\nLoading BLIP base model...")

    processor = BlipProcessor.from_pretrained(BLIP_BASE)

    base_blip = BlipForConditionalGeneration.from_pretrained(
        BLIP_BASE
    ).to(device)

    print("Applying BLIP adapter...")

    blip_model = PeftModel.from_pretrained(
        base_blip,
        str(BLIP_ADAPTER),
        local_files_only=True
    ).to(device)

    blip_model.eval()

    print("✔ BLIP ready")


    # =====================
    # QWEN GGUF (llama.cpp)
    # =====================

    llm = Llama(
            model_path=str(QWEN_GGUF),
            n_ctx=4096,
            n_threads=os.cpu_count(),
            n_batch=1024,
            n_gpu_layers=0,
            verbose=False
        )

    # =====================
    # EMBEDDING MODEL
    # =====================

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": str(device)},
        encode_kwargs={"normalize_embeddings": True}
    )

    # =====================
    # CHROMADB
    # =====================

    db = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )

    return processor, blip_model, llm, db

# =========================================================
# BLIP CAPTION
# =========================================================

def generate_caption(image: Image.Image, processor, blip_model) -> str:
    inputs = processor(image, return_tensors="pt").to("cpu")

    with torch.inference_mode():
        output = blip_model.generate(
            **inputs,
            max_new_tokens=40
        )

    caption = processor.decode(output[0], skip_special_tokens=True).strip()

    return caption

# =========================================================
# QWEN JSON EXTRACTION
# =========================================================

def extract_json(current_caption: str, history_context: str, llm):

    prompt = f"""
You are an AI system for drone waste monitoring.

Extract information from the scene description.

Return ONLY JSON.

Rules:
- objects_detected must be a LIST OF STRINGS
- Do NOT use nested objects
- Follow the schema exactly

Schema:

{{
 "objects_detected": ["object1","object2"],
 "caption": "short description",
 "severity_score": 1-10,
 "Emergency situation": 0-10
}}

Scene:
{current_caption}

Context:
{history_context}
"""

    output = llm(
        prompt,
        max_tokens=120,
        temperature=0.05,
        stop=["```"]
    )

    result = output["choices"][0]["text"].strip()

    try:
        # -----------------------------
        # 1. CLEAN OUTPUT
        # -----------------------------
        cleaned = re.sub(r"```json|```", "", result).strip()

        # -----------------------------
        # 2. EXTRACT JSON SAFELY
        # -----------------------------
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)

        if match:
            json_str = match.group(0)
        else:
            # fallback: try to recover partial JSON
            start = cleaned.find("{")
            end = cleaned.rfind("}") + 1
            json_str = cleaned[start:end] if start != -1 and end != -1 else "{}"

        parsed = json.loads(json_str)

    except Exception as e:
        print("JSON parsing failed:", e)
        parsed = {}

    # -----------------------------
    # 3. FORCE STRUCTURE
    # -----------------------------
    parsed["objects_detected"] = parsed.get("objects_detected", [])
    parsed["caption"] = parsed.get("caption", current_caption)
    parsed["severity_score"] = parsed.get("severity_score", 1)
    parsed["Emergency situation"] = parsed.get("Emergency situation", 0)

    # -----------------------------
    # 4. FIX TYPES (VERY IMPORTANT)
    # -----------------------------
    safe_objects = []

    for obj in parsed["objects_detected"]:
        if isinstance(obj, dict):
            # extract value if dict
            val = list(obj.values())[0] if obj else "unknown"
            safe_objects.append(str(val))
        else:
            safe_objects.append(str(obj))

    parsed["objects_detected"] = safe_objects

    parsed["severity_score"] = clamp_int(parsed["severity_score"], 1, 10, 1)
    parsed["Emergency situation"] = clamp_int(parsed["Emergency situation"], 0, 10, 0)

    return parsed, result

def generate_summary(current_caption: str, history_context: str, llm):

    prompt = f"""
You are a Drone Intelligence Analyst.

Write a short one-sentence summary of the drone observation.

Historical context:
{history_context}

Current observation:
{current_caption}

Summary:
"""

    output = llm(
        prompt,
        max_tokens=60,
        temperature=0.3
    )

    summary = output["choices"][0]["text"].strip()

    # -----------------------------
    # CLEAN BAD OUTPUT
    # -----------------------------
    summary = re.sub(r"^(Summary:|Here is the summary:)", "", summary, flags=re.IGNORECASE).strip()

    # fallback safety
    if len(summary) < 5:
        summary = current_caption

    return summary

# =========================================================
# MEMORY STORAGE
# =========================================================

# =========================================================
# MEMORY STORAGE
# =========================================================

def scene_to_memory_text(scene):
    # Safely handle whatever weird format the LLM outputs for objects
    raw_objects = scene.get("objects_detected", [])
    
    if isinstance(raw_objects, list):
        # Force every item to be a string
        clean_objects = [str(obj) for obj in raw_objects]
        objs = ", ".join(clean_objects) if clean_objects else "none"
    else:
        # If it didn't even output a list, just stringify the whole thing
        objs = str(raw_objects)

    return (
        f"At {scene['timestamp']} near location {scene['location']}, "
        f"{scene['summary']}. "
        f"Caption: {scene['caption']}. "
        f"Objects detected: {objs}. "
        f"Severity score: {scene['severity_score']}. "
        f"Emergency situation: {scene['Emergency situation']}."
    )


def store_scene(db, scene):
    memory_text = scene_to_memory_text(scene)
    metadata = {
        "image_id": scene["image_id"],
        "timestamp": scene["timestamp"],
        "location": scene["location"],
        "lat": scene["location"][0],
        "lon": scene["location"][1],
        "severity_score": int(scene["severity_score"]),
        "Emergency situation": int(scene["Emergency situation"]),
        "caption": scene["caption"],
        "summary": scene["summary"]
    }

    doc_id = f"{scene['image_id']}|{scene['timestamp']}"
    db.add_texts(
        texts=[memory_text],
        metadatas=[metadata],
        ids=[doc_id]
    )



# =========================================================
# HYBRID RETRIEVAL
# =========================================================

def build_history_context(db, caption, current_time, current_location):
    if db._collection.count() == 0:
        return "No history available.", []

    # Get more candidates than needed to allow for temporal/spatial reranking
    candidates = db.similarity_search_with_score(caption, k=MAX_RETRIEVAL_CANDIDATES)
    ranked = []

    for doc, raw_score in candidates:
        meta = doc.metadata
        try:
            # Fix: Ensure metadata values are parsed correctly from Chroma
            past_time = parse_timestamp(meta["timestamp"])
            past_lat = float(meta.get("lat", current_location[0]))
            past_lon = float(meta.get("lon", current_location[1]))
            past_loc = [past_lat, past_lon]

            # Convert distance score (L2) to similarity [0,1]
            similarity = 1.0 / (1.0 + float(raw_score))
            
            t_score = time_score(current_time, past_time)
            d_score = distance_score(current_location, past_loc)

            # Weighting
            final_score = (
                SIMILARITY_WEIGHT * similarity +
                TIME_WEIGHT * t_score +
                DISTANCE_WEIGHT * d_score
            )

            ranked.append({
                "doc": doc,
                "final_score": round(final_score, 4),
                "similarity": round(similarity, 4),
                "time_score": round(t_score, 4),
                "distance_score": round(d_score, 4)
            })
        except Exception as e:
            continue

    ranked.sort(key=lambda x: x["final_score"], reverse=True)
    selected = ranked[:FINAL_CONTEXT_ITEMS]
    
    context_lines = [item["doc"].page_content for item in selected]
    return "\n---\n".join(context_lines), selected

# =========================================================
# REPORT GENERATION
# =========================================================

def generate_report_now():
    if not REPORT_AVAILABLE:
        return False, "generate_report.py not found or failed to import."

    if not DATASET_FILE.exists():
        return False, "surveillance_data.json not found."

    report_file = BASE_DIR / f"waste_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"

    try:
        create_report(
            input_path=DATASET_FILE,
            output_path=report_file,
            make_pdf=True
        )
        return True, str(report_file.name)
    except Exception as e:
        return False, str(e)


# =========================================================
# STREAMLIT UI
# =========================================================

st.title("Context-Aware Drone Surveillance AI")

processor, blip_model, llm, db = load_resources()

with st.sidebar:
    st.subheader("System")
    st.write(f"Stored memories: {db._collection.count()}")
    if st.button("Clear local memory"):
        try:
            if db._collection.count() > 0:
                ids = db._collection.get().get("ids", [])
                if ids:
                    db._collection.delete(ids=ids)
            if DATASET_FILE.exists():
                DATASET_FILE.unlink()
            st.cache_resource.clear()
            gc.collect()
            st.success("Memory cleared. Reload the app.")
        except Exception as e:
            st.error(f"Failed to clear memory: {e}")

    if st.button("Generate Report from Current JSON"):
        ok, msg = generate_report_now()
        if ok:
            st.success(f"Report generated: {msg}")
        else:
            st.error(msg)

uploaded = st.file_uploader(
    "Upload drone image",
    type=["jpg", "jpeg", "png", "webp"]
)

manual_timestamp = st.text_input(
    "Timestamp (optional, format YYYY-MM-DD HH:MM:SS)",
    value=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
)

use_random_loc = st.checkbox("Use random Kharagpur-area location", value=True)

if not use_random_loc:
    col_a, col_b = st.columns(2)
    with col_a:
        lat_input = st.number_input("Latitude", value=22.320000, format="%.6f")
    with col_b:
        lon_input = st.number_input("Longitude", value=87.315000, format="%.6f")

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption=uploaded.name, width=500)

    if st.button("Process Image"):
        with st.spinner("Running BLIP + hybrid RAG + Qwen..."):
            # current frame metadata
            try:
                current_time = parse_timestamp(manual_timestamp)
                timestamp_str = manual_timestamp
            except Exception:
                current_time = datetime.now()
                timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S")

            current_location = random_location() if use_random_loc else [round(lat_input, 6), round(lon_input, 6)]

            # 1. BLIP caption
            caption = generate_caption(image, processor, blip_model)

            # 2. Retrieve history
            history_context, ranked_items = build_history_context(
                db=db,
                caption=caption,
                current_time=current_time,
                current_location=current_location
            )

            # 3. Qwen reasoning
            extracted, raw_output = extract_json(
                current_caption=caption,
                history_context=history_context,
                llm=llm
            )

            summary = generate_summary(
                current_caption=caption,
                history_context=history_context,
                llm=llm
            )

            # 4. Build scene record
            scene = {
                "image_id": uploaded.name,
                "timestamp": timestamp_str,
                "location": current_location,
                "objects_detected": extracted.get("objects_detected", []),
                "caption": extracted.get("caption", caption),
                "summary": summary,
                "severity_score": extracted.get("severity_score", 1),
                "Emergency situation": extracted.get("Emergency situation", 0)
            }

            # 5. Save to DB + JSON
            store_scene(db, scene)
            with file_lock:
                append_to_json_file(scene)

        st.success("Scene processed and stored.")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("BLIP Caption")
            st.write(caption)

            st.subheader("Generated JSON")
            st.json(scene)

        with col2:
            st.subheader("Retrieved Context")
            st.write(history_context if history_context else "No relevant history found.")

            if ranked_items:
                st.subheader("Retrieval Ranking")
                ranking_rows = []
                for idx, item in enumerate(ranked_items, start=1):
                    ranking_rows.append({
                        "rank": idx,
                        "final_score": item["final_score"],
                        "similarity": item["similarity"],
                        "time_score": item["time_score"],
                        "distance_score": item["distance_score"],
                        "text": item["doc"].page_content[:140] + "..."
                    })
                st.dataframe(ranking_rows, use_container_width=True)

        with st.expander("Raw Qwen output"):
            st.code(raw_output)

st.divider()

st.subheader("Ask a context-aware question")

query = st.text_input("Example: Why is garbage present on the road?")

if st.button("Ask Question") and query:
    if db._collection.count() == 0:
        st.warning("No scene memories stored yet.")
    else:
        current_time = datetime.now()
        current_location = random_location()

        with st.spinner("Retrieving history and reasoning..."):
            history_context, ranked_items = build_history_context(
                db=db,
                caption=query,
                current_time=current_time,
                current_location=current_location
            )

            answer_json, raw_output = extract_json(
                current_caption=query,
                history_context=history_context,
                llm=llm
            )

        st.subheader("Retrieved Context")
        st.write(history_context if history_context else "No relevant history found.")

        st.subheader("Answer JSON")
        st.json(answer_json)

        with st.expander("Raw model output"):
            st.code(raw_output)

