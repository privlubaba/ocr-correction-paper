# step2_ocr.py
# FILE TYPE: .py — run with: python step2_ocr.py
# PURPOSE: Run Tesseract, EasyOCR, PaddleOCR on all remaining samples
# OUTPUT: outputs/tesseract_results.json
#         outputs/easyocr_results.json
#         outputs/paddleocr_results.json

import json
import os
import re
from datasets import load_from_disk
from PIL import Image
import pytesseract
import easyocr
from paddleocr import PaddleOCR

# ── Load dataset and remaining indices from step 1 ─────────────
combined = load_from_disk("data/combined_dataset")
with open("data/remaining_indices.json", "r") as f:
    remaining_indices = json.load(f)

SAMPLE_LIMIT = 200  # increase to len(remaining_indices) for full run
samples = combined.select(remaining_indices[:SAMPLE_LIMIT])
print(f"Processing {len(samples)} samples through 3 OCR engines")

# ── Language detector (Section 4.2 of paper) ──────────────────
def detect_language(text):
    if not text or not text.strip():
        return "unknown"
    arabic_chars = len(re.findall(r'[؀-ۿ]', text))
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    total = arabic_chars + english_chars
    if total == 0:
        return "numeric"
    ratio = arabic_chars / total
    if ratio > 0.80:
        return "arabic"
    elif ratio < 0.20:
        return "english"
    else:
        return "bilingual"

def get_ground_truth(sample):
    return (sample.get("ground_truth") or sample.get("text") or
            sample.get("answer") or "")

def get_image(sample) -> Image.Image | None:
    img = sample.get("image")
    if img is None:
        return None
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    return img.convert("RGB")

def save_temp(img: Image.Image, idx: int) -> str:
    path = f"data/temp_{idx}.jpg"
    img.save(path, format="JPEG")
    return path

# ── ENGINE 1: PaddleOCR (slowest — run first) ─────────────────
print("\n[1/3] Running PaddleOCR...")
paddle = PaddleOCR(lang='ar')
paddle_results = []

for i, sample in enumerate(samples):
    try:
        img = get_image(sample)
        if img is None:
            paddle_results.append({"index": remaining_indices[i], "ocr_text": "", "language": "unknown", "error": "no image"})
            continue

        temp_path = save_temp(img, i)
        result = paddle.ocr(temp_path)
        text = ""
        if result and result[0]:
            text = " ".join([line[1][0] for line in result[0] if line[1]])
        os.remove(temp_path)

        paddle_results.append({
            "index": remaining_indices[i],
            "ground_truth": get_ground_truth(sample),
            "ocr_text": text,
            "language": detect_language(text),
        })

        if i % 50 == 0:
            print(f"  PaddleOCR: {i}/{len(samples)}")

    except Exception as e:
        paddle_results.append({"index": remaining_indices[i], "ocr_text": "", "language": "unknown", "error": str(e)})

with open("outputs/paddleocr_results.json", "w", encoding="utf-8") as f:
    json.dump(paddle_results, f, ensure_ascii=False, indent=2)
print(f"PaddleOCR done. Saved {len(paddle_results)} results.")

# ── ENGINE 2: EasyOCR ──────────────────────────────────────────
print("\n[2/3] Running EasyOCR...")
reader = easyocr.Reader(['ar', 'en'], gpu=False)
easy_results = []

for i, sample in enumerate(samples):
    try:
        img = get_image(sample)
        if img is None:
            easy_results.append({"index": remaining_indices[i], "ocr_text": "", "language": "unknown", "error": "no image"})
            continue

        temp_path = save_temp(img, i)
        result = reader.readtext(temp_path)
        text = " ".join([r[1] for r in result])
        os.remove(temp_path)

        easy_results.append({
            "index": remaining_indices[i],
            "ground_truth": get_ground_truth(sample),
            "ocr_text": text,
            "language": detect_language(text),
        })

        if i % 50 == 0:
            print(f"  EasyOCR: {i}/{len(samples)}")

    except Exception as e:
        easy_results.append({"index": remaining_indices[i], "ocr_text": "", "language": "unknown", "error": str(e)})

with open("outputs/easyocr_results.json", "w", encoding="utf-8") as f:
    json.dump(easy_results, f, ensure_ascii=False, indent=2)
print(f"EasyOCR done. Saved {len(easy_results)} results.")

# ── ENGINE 3: Tesseract ────────────────────────────────────────
print("\n[3/3] Running Tesseract...")
tess_results = []

for i, sample in enumerate(samples):
    try:
        img = get_image(sample)
        if img is None:
            tess_results.append({"index": remaining_indices[i], "ocr_text": "", "language": "unknown", "error": "no image"})
            continue

        text = pytesseract.image_to_string(img, lang='ara+eng')

        tess_results.append({
            "index": remaining_indices[i],
            "ground_truth": get_ground_truth(sample),
            "ocr_text": text,
            "language": detect_language(text),
        })

        if i % 50 == 0:
            print(f"  Tesseract: {i}/{len(samples)}")

    except Exception as e:
        tess_results.append({"index": remaining_indices[i], "ocr_text": "", "language": "unknown", "error": str(e)})

with open("outputs/tesseract_results.json", "w", encoding="utf-8") as f:
    json.dump(tess_results, f, ensure_ascii=False, indent=2)
print(f"Tesseract done. Saved {len(tess_results)} results.")
print("\nSTEP 2 COMPLETE — all three engines done")
