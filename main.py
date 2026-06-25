"""
OCR Correction Paper — Main Entry Point
Runs the full pipeline: setup → OCR → metrics → error analysis → systems comparison
"""

from step1_setup import run_setup
from step2_ocr import run_ocr
from step3_metrics import run_metrics
from step4_error_analysis import run_error_analysis
from step5_systems import run_systems_comparison


def main():
    print("=== OCR Correction Pipeline ===\n")

    print("[1/5] Setup...")
    run_setup()

    print("[2/5] Running OCR...")
    run_ocr()

    print("[3/5] Computing metrics...")
    run_metrics()

    print("[4/5] Analysing errors...")
    run_error_analysis()

    print("[5/5] Comparing systems...")
    run_systems_comparison()

    print("\nDone. Results saved to results/")


if __name__ == "__main__":
    main()
