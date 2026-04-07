"""
Full Drone Waste Surveillance Pipeline
"""

import os
import json
import random
import argparse
import re

from pathlib import Path
from datetime import datetime, timedelta
from PIL import Image
from tqdm import tqdm

import torch

from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    AutoTokenizer,
    AutoModelForCausalLM
)

from peft import PeftModel


# ==============================
# PATHS
# ==============================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "Test_images"

BLIP_ADAPTER = BASE_DIR / "model" / "Blip_model"
QWEN_ADAPTER = BASE_DIR / "model" / "qwen_waste_slm"

OUTPUT_JSON = BASE_DIR / "surveillance_data.json"

BLIP_BASE = "Salesforce/blip-image-captioning-base"
QWEN_BASE = "Qwen/Qwen2.5-1.5B-Instruct"


# ==============================
# REPORT GENERATOR
# ==============================

from generate_report import generate as create_report


# ==============================
# RANDOM GEO + TIME
# ==============================

def random_location():

    lat = random.uniform(22.310, 22.330)
    lon = random.uniform(87.300, 87.325)

    return [round(lat,6), round(lon,6)]


def random_timestamp():

    start = datetime(2026,3,1)
    end = datetime(2026,3,10)

    delta = end-start

    seconds = random.randint(0,int(delta.total_seconds()))

    ts = start + timedelta(seconds=seconds)

    return ts.strftime("%Y-%m-%d %H:%M:%S")


# ==============================
# LOAD MODELS
# ==============================

def load_models():

    device = "cpu"

    print("\nLoading BLIP base model...")

    processor = BlipProcessor.from_pretrained(BLIP_BASE)

    base_blip = BlipForConditionalGeneration.from_pretrained(
        BLIP_BASE
    ).to(device)

    print("Applying BLIP adapter...")

    blip_model = PeftModel.from_pretrained(
        base_blip,
        BLIP_ADAPTER
    ).to(device)

    blip_model.eval()

    print("✔ BLIP ready")


    print("\nLoading Qwen base model...")

    tokenizer = AutoTokenizer.from_pretrained(QWEN_BASE)

    base_qwen = AutoModelForCausalLM.from_pretrained(
        QWEN_BASE,
        torch_dtype=torch.float32
    ).to(device)

    print("Applying Qwen adapter...")

    qwen_model = PeftModel.from_pretrained(
        base_qwen,
        QWEN_ADAPTER
    ).to(device)

    qwen_model.eval()

    print("✔ Qwen SLM ready")

    return processor, blip_model, tokenizer, qwen_model


# ==============================
# BLIP CAPTION
# ==============================

def generate_caption(image_path, processor, model):

    image = Image.open(image_path).convert("RGB")

    inputs = processor(image, return_tensors="pt")

    with torch.no_grad():

        out = model.generate(**inputs, max_new_tokens=40)

    caption = processor.decode(out[0], skip_special_tokens=True)

    print("\n==============================")
    print("BLIP CAPTION")
    print("==============================")
    print(caption)

    return caption


# ==============================
# SLM EXTRACTION
# ==============================

def extract_json(description, tokenizer, model):

    prompt = f"""
You are an AI system for drone waste monitoring.

Extract the following fields from the scene description.

Return ONLY valid JSON.

Fields:
objects_detected (list of strings)
caption (short text)
severity_score (1-10)
Emergency situation (0-10)

Scene description:
{description}

JSON:
"""

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False
        )

    # remove prompt tokens from output
    generated_tokens = outputs[0][inputs["input_ids"].shape[-1]:]

    result = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    print("\n==============================")
    print("SLM RAW OUTPUT")
    print("==============================")
    print(result)

    try:

        # remove markdown code blocks if present
        result = result.replace("```json", "").replace("```", "").strip()

        # find JSON start and end
        start = result.find("{")
        end = result.rfind("}") + 1

        json_str = result[start:end]

        parsed = json.loads(json_str)

        # ensure required keys exist
        parsed.setdefault("objects_detected", [])
        parsed.setdefault("caption", description)
        parsed.setdefault("severity_score", 1)
        parsed.setdefault("Emergency situation", 0)

        print("\nParsed JSON:")
        print(parsed)

        return parsed

    except Exception as e:

        print("\nJSON parsing failed:", e)

        return {
            "objects_detected": [],
            "caption": description,
            "severity_score": 1,
            "Emergency situation": 0
        }

# ==============================
# MAIN PIPELINE
# ==============================

def run_pipeline(image_dir, limit):

    processor, blip_model, tokenizer, qwen_model = load_models()

    images = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".jpg",".jpeg",".png",".webp"))
    ])

    if limit>0:
        images = images[:limit]

    print(f"\nProcessing {len(images)} images...\n")

    records=[]

    for img_name in tqdm(images):

        path = image_dir/img_name

        caption = generate_caption(path, processor, blip_model)

        data = extract_json(caption, tokenizer, qwen_model)

        record = {

            "image_id": img_name,
            "timestamp": random_timestamp(),
            "location": random_location(),

            "objects_detected": data.get("objects_detected",[]),

            "caption": data.get("caption",caption),

            "severity_score": data.get("severity_score",1),

            "Emergency situation": data.get("Emergency situation",0)

        }

        records.append(record)


    with open(OUTPUT_JSON,"w") as f:

        json.dump(records,f,indent=4)


    print("\nDataset saved →",OUTPUT_JSON)


    report_file = BASE_DIR / f"waste_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"

    create_report(

        input_path=OUTPUT_JSON,
        output_path=report_file,
        make_pdf=True

    )

    print("\nReport generated:",report_file.name)


# ==============================
# CLI
# ==============================

if __name__=="__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-dir",
        type=Path,
        default=IMAGE_DIR
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    args = parser.parse_args()

    run_pipeline(args.image_dir,args.limit)

    