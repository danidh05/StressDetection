"""
diagnose_csv.py — updated for master_features.csv schema
"""
import argparse
import pandas as pd
import numpy as np

FEATURES = [
    'EAR_mean','EAR_std','EAR_min','EAR_max','EAR_range',
    'blink_mean','blink_std','blink_min','blink_max','blink_range',
    'gaze_mean','gaze_std','gaze_min','gaze_max','gaze_range',
    'brow_mean','brow_std','brow_min','brow_max','brow_range',
    'lip_mean','lip_std','lip_min','lip_max','lip_range',
    'valence_mean','valence_std','valence_min','valence_max',
]

def diagnose(csv_path):
    df = pd.read_csv(csv_path)

    print("=" * 60)
    print("BASIC INFO")
    print("=" * 60)
    print(f"Total rows:     {len(df)}")
    print(f"Participants:   {df['participant'].nunique()} → {sorted(df['participant'].unique())}")
    print(f"Tasks:          {sorted(df['task'].unique())}")
    print(f"Labels:         {df['label'].value_counts().to_dict()}")
    print()

    print("=" * 60)
    print("CHECK 1 — Feature magnitude T1 vs T3 (normalization indicator)")
    print("=" * 60)
    t1 = df[df['task'] == 'T1']
    t3 = df[df['task'] == 'T3']
    check = ['EAR_mean','gaze_mean','gaze_std','brow_mean','lip_mean']
    print(f"{'Feature':<15} {'T1 mean':>10} {'T1 std':>10} {'T3 mean':>10} {'T3 std':>10}")
    print("-" * 55)
    for f in check:
        print(f"{f:<15} {t1[f].mean():>10.4f} {t1[f].std():>10.4f} {t3[f].mean():>10.4f} {t3[f].std():>10.4f}")
    print()
    print("INTERPRETATION:")
    print("  T1 and T3 in similar ranges → RAW values (good)")
    print("  T1 near zero, T3 large      → NORMALIZED (leakage risk)")
    print()

    print("=" * 60)
    print("CHECK 2 — gaze_std T1 vs T2 vs T3 (the flagged feature)")
    print("=" * 60)
    for task in ['T1','T2','T3']:
        s = df[df['task'] == task]['gaze_std']
        print(f"  Task {task}: mean={s.mean():.4f}  std={s.std():.4f}  min={s.min():.4f}  max={s.max():.4f}")
    print()

    print("=" * 60)
    print("CHECK 3 — Class balance after T2 exclusion")
    print("=" * 60)
    train_df = df[df['task'].isin(['T1','T3'])]
    counts = train_df['label'].value_counts().sort_index()
    print(f"  Label 0 (T1): {counts.get(0,0)} windows")
    print(f"  Label 1 (T3): {counts.get(1,0)} windows")
    print(f"  Ratio: {counts.get(0,1)/counts.get(1,1):.2f}:1")
    print()

    print("=" * 60)
    print("CHECK 4 — Windows per participant (T1+T3)")
    print("=" * 60)
    cpp = train_df.groupby('participant').size()
    print(f"  Min: {cpp.min()}  Max: {cpp.max()}  Mean: {cpp.mean():.1f}")
    low = cpp[cpp < 100]
    if len(low):
        print(f"  WARNING — low window count: {list(low.index)}")
    else:
        print("  All participants >= 100 windows.")
    print()

    print("=" * 60)
    print("CHECK 5 — Missing values")
    print("=" * 60)
    missing = df[FEATURES].isnull().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        print("  No missing values.")
    else:
        print(missing.to_string())
    print()

    print("=" * 60)
    print("VERDICT")
    print("=" * 60)
    t1_gaze = t1['gaze_std'].mean()
    t3_gaze = t3['gaze_std'].mean()
    ratio   = abs(t1_gaze) / (abs(t3_gaze) + 1e-9)
    if ratio > 5:
        print("  ⚠  gaze_std T1 >> T3 — likely NORMALIZED. Leakage risk.")
        print("     Model will still run safely with fold-level z-scoring.")
    else:
        print("  ✓  T1 and T3 gaze in similar ranges — likely RAW. Safe to train.")
    print()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    args = parser.parse_args()
    diagnose(args.csv)
