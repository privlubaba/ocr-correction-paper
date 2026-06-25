# step1_setup.py — UPDATED
# Loads KITAB-Bench correctly as a combination of its sub-datasets
# Schema for all: image (PIL), question (str), answer (ground truth str)

from datasets import load_dataset, concatenate_datasets
import json
import random
import os

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ── All KITAB-Bench sub-datasets to load ───────────────────────
KITAB_DATASETS = [
    "ahmedheakl/arocrbench_patsocr",       # 500 — printed Arabic
    "ahmedheakl/arocrbench_hindawi",        # 200 — Arabic books
    "ahmedheakl/arocrbench_tables",         # 456 — structured docs
    "ahmedheakl/arocrbench_adab",           # 200 — literary text
    "ahmedheakl/arocrbench_ourslines",      # line-level OCR
]

# Also load the Arabic datasets the user already found
EXTRA_DATASETS = [
    "ahmedheakl/arabic_ocrisi",            # 2,354 — largest
    "ahmedheakl/arabic_patsocr",           # 520  — printed
    "ahmedheakl/arabic_arabicocr",         # 480  — general
]

print("Loading KITAB-Bench sub-datasets...")
all_splits = []

for name in KITAB_DATASETS:
    try:
        ds = load_dataset(name)
        split = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
        split = split.rename_column("answer", "ground_truth")
        all_splits.append(split)
        print(f"  + {name}: {len(split)} samples")
    except Exception as e:
        print(f"  - {name}: {e}")

print("\nLoading extra Arabic OCR datasets...")
for name in EXTRA_DATASETS:
    try:
        ds = load_dataset(name)
        split = ds["train"] if "train" in ds else ds[list(ds.keys())[0]]
        split = split.rename_column("answer", "ground_truth")
        all_splits.append(split)
        print(f"  + {name}: {len(split)} samples")
    except Exception as e:
        print(f"  - {name}: {e}")

# ── Combine all into one dataset ───────────────────────────────
combined = concatenate_datasets(all_splits)
print(f"\nTotal combined samples: {len(combined)}")

# ── Convert to list for indexing ───────────────────────────────
samples = list(combined)

# ── Lock held-out set IMMEDIATELY ─────────────────────────────
random.seed(42)
all_indices = list(range(len(samples)))
random.shuffle(all_indices)

held_out_indices  = all_indices[:70]
remaining_indices = all_indices[70:]

with open("data/held_out_indices.json", "w") as f:
    json.dump(held_out_indices, f)
print(f"\nHeld-out set locked: {len(held_out_indices)} samples")
print("Saved to data/held_out_indices.json — DO NOT TOUCH AGAIN")

# Save remaining metadata as JSON (PIL images can't serialize)
remaining_samples = []
for i in remaining_indices:
    s = samples[i]
    remaining_samples.append({
        "index": i,
        "ground_truth": s.get("ground_truth", "") or s.get("answer", ""),
    })

with open("data/remaining_indices.json", "w") as f:
    json.dump(remaining_indices, f)

with open("data/remaining_metadata.json", "w", encoding="utf-8") as f:
    json.dump(remaining_samples, f, ensure_ascii=False, indent=2)

# Save combined dataset to disk for reloading in later steps
combined.save_to_disk("data/combined_dataset")
print(f"Combined dataset saved to data/combined_dataset/")
print(f"Remaining for experiments: {len(remaining_indices)} samples")
print("\nSTEP 1 COMPLETE")
