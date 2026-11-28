"""
Generate Final Benchmark Comparison Table, Charts, and Markdown Report.
Wrapper calling scripts.compare_models.build_comparison()
"""

import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent
sys.path.append(str(ROOT_DIR))

from scripts.compare_models import build_comparison

if __name__ == "__main__":
    print("Executing generate_final_table.py...")
    df = build_comparison()
    print("\nFinal Benchmark Comparison Table:")
    print("=" * 110)
    print(df.to_string(index=False))
    print("=" * 110)
