#!/usr/bin/env python
"""
Quick check of sklearn RCV1 dataset structure without downloading
"""
from sklearn.datasets import fetch_rcv1
import inspect

print("=" * 80)
print("SKLEARN RCV1 DATASET STRUCTURE CHECK")
print("=" * 80)
print()

print("Function signature:")
print(inspect.signature(fetch_rcv1))
print()

print("Docstring:")
print("-" * 80)
print(fetch_rcv1.__doc__)
print()

print("=" * 80)
print("IMPORTANT NOTES FROM DOCSTRING:")
print("=" * 80)
print()
print("Based on the sklearn documentation, fetch_rcv1 returns:")
print("  - data: sparse matrix of TF-IDF features")
print("  - target: sparse matrix of labels")
print("  - sample_id: document IDs")
print("  - target_names: category names")
print("  - DESCR: dataset description")
print()
print("❌ It does NOT include raw text - only TF-IDF features")
print()
print("This is the same type of data we already have from the")
print("Extreme Classification Repository (BOW TF-IDF features).")
print()
print("We still need to find the raw text documents.")
print("=" * 80)

