# step3_metrics.py
# FILE TYPE: .py — run with: python step3_metrics.py
# PURPOSE: Compute CER, WER, BLEU per engine per segment type
# OUTPUT: results/baseline_metrics.json  ← paste into Table 2
#         results/baseline_metrics.csv   ← open in Excel to review

import json
import csv
import jiwer
from sacrebleu.metrics import BLEU

bleu_metric = BLEU(effective_order=True)


def compute_metrics(results):
    by_lang = {"arabic": [], "english": [], "bilingual": [], "all": []}

    for r in results:
        gt   = r.get("ground_truth", "").strip()
        pred = r.get("ocr_text", "").strip()
        lang = r.get("language", "unknown")

        if not gt or not pred:
            continue

        by_lang["all"].append((gt, pred))
        if lang in by_lang:
            by_lang[lang].append((gt, pred))

    metrics = {}
    for segment, pairs in by_lang.items():
        if not pairs:
            metrics[segment] = {"cer": None, "wer": None, "bleu": None, "count": 0}
            continue

        gts   = [p[0] for p in pairs]
        preds = [p[1] for p in pairs]

        cer = jiwer.cer(gts, preds)
        wer = jiwer.wer(gts, preds)

        try:
            bleu = bleu_metric.corpus_score(preds, [gts]).score
        except Exception:
            bleu = 0.0

        metrics[segment] = {
            "cer":   round(cer * 100, 2),
            "wer":   round(wer * 100, 2),
            "bleu":  round(bleu, 2),
            "count": len(pairs),
        }

    return metrics


engines = {
    "Tesseract 5.0":      "outputs/tesseract_results.json",
    "EasyOCR 1.7":        "outputs/easyocr_results.json",
    "PaddleOCR PP-OCRv5": "outputs/paddleocr_results.json",
}

all_metrics = {}

for engine_name, path in engines.items():
    print(f"\nComputing metrics for {engine_name}...")
    with open(path, "r", encoding="utf-8") as f:
        results = json.load(f)

    metrics = compute_metrics(results)
    all_metrics[engine_name] = metrics

    for seg in ["arabic", "english", "bilingual", "all"]:
        m = metrics[seg]
        print(f"  {seg:10s} — CER: {m['cer']}%  WER: {m['wer']}%  BLEU: {m['bleu']}  (n={m['count']})")

# Save JSON
with open("results/baseline_metrics.json", "w") as f:
    json.dump(all_metrics, f, indent=2)

# Save CSV — paste directly into Table 2
with open("results/baseline_metrics.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Engine", "Segment", "CER%", "WER%", "BLEU", "N"])
    for engine, segs in all_metrics.items():
        for seg, m in segs.items():
            writer.writerow([engine, seg, m["cer"], m["wer"], m["bleu"], m["count"]])

print("\nSTEP 3 COMPLETE")
print("Open results/baseline_metrics.csv — copy numbers into Table 2 in Overleaf")
