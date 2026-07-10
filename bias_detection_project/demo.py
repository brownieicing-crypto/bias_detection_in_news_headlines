"""
demo.py  –  Run demo analysis on three sample headlines (no user input needed)
Usage:  python demo.py
"""

from bias_detection import analyze_headline

SAMPLES = [
    "Scientists release findings on rising sea levels in new climate study",
    "Government's controversial healthcare bill raises concerns among opposition leaders",
    "CORRUPT politician DESTROYS economy — citizens left devastated and betrayed!",
]

if __name__ == "__main__":
    for i, headline in enumerate(SAMPLES, 1):
        print(f"\n{'='*62}")
        print(f"  SAMPLE {i} of {len(SAMPLES)}")
        analyze_headline(headline, save_path=f"demo_result_{i}.png")
        print()
    print("\n[✓] All demo results saved as demo_result_1.png, demo_result_2.png, demo_result_3.png")
