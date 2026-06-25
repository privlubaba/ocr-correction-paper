# step5_systems.py
# FILE TYPE: .py — run with: python step5_systems.py
# PURPOSE: Run Systems 1, 2, 3 on held-out test set
# OUTPUT: results/system_comparison.csv  ← paste into Tables 4, 5, 6
# REQUIRES: OPENAI_API_KEY set in environment

import json
import csv
import os
import re
import jiwer
from datasets import load_from_disk
from PIL import Image
import pytesseract
from openai import OpenAI
from sacrebleu.metrics import BLEU

client      = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
bleu_metric = BLEU(effective_order=True)

# ── Load held-out samples from the dataset saved in step 1 ─────
combined = load_from_disk("data/combined_dataset")
with open("data/held_out_indices.json") as f:
    held_out_indices = json.load(f)

held_out = combined.select(held_out_indices)
print(f"Held-out set: {len(held_out)} samples")


# ── Helpers ────────────────────────────────────────────────────
def detect_language(text):
    if not text:
        return "unknown"
    arabic  = len(re.findall(r'[؀-ۿ]', text))
    english = len(re.findall(r'[a-zA-Z]', text))
    total   = arabic + english
    if total == 0:
        return "numeric"
    ratio = arabic / total
    if ratio > 0.80:
        return "arabic"
    elif ratio < 0.20:
        return "english"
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


# ── System 2 — zero-shot monolingual prompt ────────────────────
def correct_system2(noisy_text):
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=300,
        messages=[{
            "role": "user",
            "content": (f"Correct OCR errors in the following text. "
                        f"Return only the corrected text, nothing else:\n{noisy_text}")
        }]
    )
    return resp.choices[0].message.content.strip()


# ── System 3 — zero-shot bilingual-aware prompt ────────────────
def correct_system3(noisy_text, lang):
    if lang == "arabic":
        prompt = (f"Correct OCR recognition errors in the following Arabic text. "
                  f"Do not translate or rephrase. Return only corrected text:\n{noisy_text}")
    elif lang == "english":
        prompt = (f"Correct OCR recognition errors in the following English text. "
                  f"Return only the corrected text:\n{noisy_text}")
    else:
        prompt = (f"The following text is from a scanned bilingual Arabic-English document. "
                  f"Correct OCR recognition errors only — do not translate, do not rephrase, "
                  f"do not reorder. Arabic runs right-to-left. English terms, proper nouns, "
                  f"and numbers must be preserved exactly. "
                  f"Return only the corrected text:\n{noisy_text}")
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.choices[0].message.content.strip()


# ── Run Tesseract on held-out set (System 1 baseline) ─────────
print("\nRunning Tesseract on held-out set...")

held_out_ocr = []
for i, sample in enumerate(held_out):
    try:
        img = get_image(sample)
        gt  = get_ground_truth(sample)

        if img is None:
            held_out_ocr.append({"index": held_out_indices[i], "ground_truth": gt,
                                  "raw_ocr": "", "language": detect_language(gt)})
            continue

        text = pytesseract.image_to_string(img, lang='ara+eng').strip()

        held_out_ocr.append({
            "index":        held_out_indices[i],
            "ground_truth": gt,
            "raw_ocr":      text,
            "language":     detect_language(gt),
        })
        if i % 10 == 0:
            print(f"  OCR: {i}/{len(held_out)}")

    except Exception as e:
        print(f"  Error sample {i}: {e}")
        held_out_ocr.append({"index": held_out_indices[i], "ground_truth": "",
                              "raw_ocr": "", "language": "unknown"})

print("Tesseract OCR on held-out done.")

# ── Run Systems 2 and 3 ────────────────────────────────────────
print("\nRunning LLM corrections (Systems 2 & 3)...")
for i, sample in enumerate(held_out_ocr):
    raw  = sample["raw_ocr"]
    lang = sample["language"]

    if not raw.strip():
        sample["system2"] = ""
        sample["system3"] = ""
        continue

    try:
        sample["system2"] = correct_system2(raw)
    except Exception as e:
        sample["system2"] = raw
        print(f"  System2 error sample {i}: {e}")

    try:
        sample["system3"] = correct_system3(raw, lang)
    except Exception as e:
        sample["system3"] = raw
        print(f"  System3 error sample {i}: {e}")

    if i % 10 == 0:
        print(f"  Corrected {i}/{len(held_out_ocr)}")

# Save raw LLM outputs for inspection
with open("results/held_out_predictions.json", "w", encoding="utf-8") as f:
    json.dump(held_out_ocr, f, ensure_ascii=False, indent=2)

# ── Score all systems ──────────────────────────────────────────
def score(pairs):
    valid = [(gt, pred) for gt, pred in pairs if gt and pred]
    if not valid:
        return None, None, None
    gts   = [p[0] for p in valid]
    preds = [p[1] for p in valid]
    cer = round(jiwer.cer(gts, preds) * 100, 2)
    wer = round(jiwer.wer(gts, preds) * 100, 2)
    try:
        bl = round(bleu_metric.corpus_score(preds, [gts]).score, 2)
    except Exception:
        bl = 0.0
    return cer, wer, bl


segments = ["arabic", "english", "bilingual", "all"]
systems  = {
    "System 1 — Raw OCR":            "raw_ocr",
    "System 2 — Zero-Shot Mono":     "system2",
    "System 3 — Zero-Shot Bi-Aware": "system3",
}

results_table = {}
for sys_name, key in systems.items():
    results_table[sys_name] = {}
    for seg in segments:
        if seg == "all":
            pairs = [(s["ground_truth"], s.get(key, "")) for s in held_out_ocr]
        else:
            pairs = [(s["ground_truth"], s.get(key, ""))
                     for s in held_out_ocr if s["language"] == seg]
        cer, wer, bl = score(pairs)
        results_table[sys_name][seg] = {
            "cer": cer, "wer": wer, "bleu": bl, "count": len(pairs)
        }

# ── Save results ───────────────────────────────────────────────
with open("results/system_comparison.json", "w") as f:
    json.dump(results_table, f, indent=2)

with open("results/system_comparison.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["System", "Segment", "CER%", "WER%", "BLEU", "N samples"])
    for sys_name, segs in results_table.items():
        for seg, m in segs.items():
            writer.writerow([sys_name, seg, m["cer"], m["wer"], m["bleu"], m["count"]])

# ── Print summary ──────────────────────────────────────────────
print("\n══ RESULTS SUMMARY ══")
for sys_name, segs in results_table.items():
    print(f"\n{sys_name}")
    for seg, m in segs.items():
        print(f"  {seg:12s} CER: {m['cer']}%  WER: {m['wer']}%  BLEU: {m['bleu']}  (n={m['count']})")

print("\nSTEP 5 COMPLETE")
print("Open results/system_comparison.csv — copy into Tables 4, 5, 6 in Overleaf")
