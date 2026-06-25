# step4_error_analysis.py
# FILE TYPE: .py — run with: python step4_error_analysis.py
# PURPOSE: Classify error samples into 6 taxonomy categories
# OUTPUT: results/error_taxonomy.csv   ← paste into Table 3
#         results/error_samples.json   ← spot-check manually

import json
import re
import random
import csv
from difflib import ndiff


def classify_error(gt_char, pred_char, lang):
    # Category 5 — Script boundary (bilingual only)
    if lang == "bilingual":
        ar = re.compile(r'[؀-ۿ]')
        en = re.compile(r'[a-zA-Z]')
        if gt_char and pred_char:
            if (ar.match(pred_char) and en.match(gt_char)) or \
               (en.match(pred_char) and ar.match(gt_char)):
                return "script_boundary"

    # Category 2 — Diacritic loss (Arabic)
    diacritics = set('ًٌٍَُِّْ')
    if gt_char in diacritics and pred_char == "":
        return "diacritic_loss"

    # Category 4 — Numeral confusion
    ar_numerals = set('٠١٢٣٤٥٦٧٨٩')
    en_numerals = set('0123456789')
    if gt_char in ar_numerals or pred_char in ar_numerals:
        return "numeral_confusion"
    if gt_char in en_numerals and pred_char in en_numerals and gt_char != pred_char:
        return "numeral_confusion"

    # Category 6 — Punctuation artifact
    punct = set('!@#$%^&*()_+-=[]{}|;:,.<>?/~`')
    if pred_char in punct and gt_char not in punct:
        return "punctuation_artifact"

    # Category 3 — Word segmentation
    if pred_char == " " and gt_char != " ":
        return "word_segmentation"

    # Category 1 — Character substitution (default)
    return "char_substitution"


def analyze_errors(results, engine_name, n=34):
    errors = []

    for r in results:
        gt   = r.get("ground_truth", "").strip()
        pred = r.get("ocr_text", "").strip()
        lang = r.get("language", "unknown")

        if not gt or not pred or gt == pred:
            continue

        diffs = list(ndiff(gt, pred))
        i = 0
        while i < len(diffs):
            tag = diffs[i][0]
            if tag == '-':
                gt_char   = diffs[i][2]
                pred_char = diffs[i + 1][2] if i + 1 < len(diffs) and diffs[i+1][0] == '+' else ""
                category  = classify_error(gt_char, pred_char, lang)
                errors.append({
                    "engine":       engine_name,
                    "gt_snippet":   gt[:50],
                    "pred_snippet": pred[:50],
                    "gt_char":      gt_char,
                    "pred_char":    pred_char,
                    "language":     lang,
                    "category":     category,
                })
            elif tag == '+':
                pred_char = diffs[i][2]
                category  = classify_error("", pred_char, lang)
                errors.append({
                    "engine":       engine_name,
                    "gt_snippet":   gt[:50],
                    "pred_snippet": pred[:50],
                    "gt_char":      "",
                    "pred_char":    pred_char,
                    "language":     lang,
                    "category":     category,
                })
            i += 1

    random.seed(42)
    return random.sample(errors, min(n, len(errors)))


engines = {
    "Tesseract 5.0":      "outputs/tesseract_results.json",
    "EasyOCR 1.7":        "outputs/easyocr_results.json",
    "PaddleOCR PP-OCRv5": "outputs/paddleocr_results.json",
}

categories = [
    "char_substitution",
    "diacritic_loss",
    "word_segmentation",
    "numeral_confusion",
    "script_boundary",
    "punctuation_artifact",
]

all_errors  = []
freq_table  = {}

for engine_name, path in engines.items():
    print(f"\nAnalyzing errors for {engine_name}...")
    with open(path, "r", encoding="utf-8") as f:
        results = json.load(f)

    errors = analyze_errors(results, engine_name, n=34)
    all_errors.extend(errors)

    counts = {c: 0 for c in categories}
    for e in errors:
        counts[e["category"]] += 1

    total = len(errors)
    freq_table[engine_name] = {
        cat: round(counts[cat] / total * 100, 1) if total > 0 else 0
        for cat in categories
    }

    print(f"  Errors sampled: {total}")
    for cat, pct in freq_table[engine_name].items():
        print(f"    {cat}: {pct}%")

# Save CSV — paste into Table 3
with open("results/error_taxonomy.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Error Category", "Tesseract %", "EasyOCR %", "PaddleOCR %"])
    for cat in categories:
        writer.writerow([
            cat.replace("_", " ").title(),
            freq_table["Tesseract 5.0"][cat],
            freq_table["EasyOCR 1.7"][cat],
            freq_table["PaddleOCR PP-OCRv5"][cat],
        ])

# Save sampled errors for manual spot-check
with open("results/error_samples.json", "w", encoding="utf-8") as f:
    json.dump(all_errors, f, ensure_ascii=False, indent=2)

print("\nSTEP 4 COMPLETE")
print("Open results/error_taxonomy.csv — copy into Table 3 in Overleaf")
print("Open results/error_samples.json — spot check 20 rows manually")
