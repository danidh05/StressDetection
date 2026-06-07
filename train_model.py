"""
train_model.py — updated for master_features.csv schema
LOSO + per-fold z-score normalization + SVM / RF / XGBoost

Usage:
    python train_model.py --csv C:\ML\StressDetection\master_features.csv
    python train_model.py --csv master_features.csv --features geometric
    python train_model.py --csv master_features.csv --features valence
"""

import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

# ----------------------------------------------------------------
# Feature columns — matched to master_features.csv
# ----------------------------------------------------------------
GEOMETRIC_FEATURES = [
    'EAR_mean','EAR_std','EAR_min','EAR_max','EAR_range',
    'blink_mean','blink_std','blink_min','blink_max','blink_range',
    'gaze_mean','gaze_std','gaze_min','gaze_max','gaze_range',
    'brow_mean','brow_std','brow_min','brow_max','brow_range',
    'lip_mean','lip_std','lip_min','lip_max','lip_range',
]

VALENCE_FEATURES = [
    'valence_mean','valence_std','valence_min','valence_max',
]

ALL_FEATURES = GEOMETRIC_FEATURES + VALENCE_FEATURES


def normalize_within_fold(X_train, X_test):
    """Fit scaler on training fold only, apply to both."""
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)


def get_classifiers():
    return {
        'SVM_RBF': SVC(
            kernel='rbf', C=1.0, gamma='scale',
            class_weight='balanced', random_state=42
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=100, class_weight='balanced',
            random_state=42, n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1,
            eval_metric='logloss', random_state=42, verbosity=0
        ),
    }


def run_loso(df, feature_cols, clf_name, clf):
    participants = sorted(df['participant'].unique())
    results = []

    for i, test_pid in enumerate(participants):
        print(f"  [{i+1:02d}/{len(participants)}] Test: {test_pid}", end='\r')

        train_df = df[df['participant'] != test_pid]
        test_df  = df[df['participant'] == test_pid]

        if test_df['label'].nunique() < 2:
            print(f"\n  WARNING: {test_pid} has only one class — skipping.")
            continue

        X_train = train_df[feature_cols].values.astype(float)
        y_train = train_df['label'].values
        X_test  = test_df[feature_cols].values.astype(float)
        y_test  = test_df['label'].values

        # Fill NaN with training column means
        col_means = np.nanmean(X_train, axis=0)
        for j in range(X_train.shape[1]):
            X_train[np.isnan(X_train[:, j]), j] = col_means[j]
            X_test[np.isnan(X_test[:, j]),   j] = col_means[j]

        X_train_s, X_test_s = normalize_within_fold(X_train, X_test)

        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)

        results.append({
            'participant':    test_pid,
            'classifier':     clf_name,
            'accuracy':       accuracy_score(y_test, y_pred),
            'f1':             f1_score(y_test, y_pred, zero_division=0),
            'balanced_acc':   balanced_accuracy_score(y_test, y_pred),
            'n_test':         len(y_test),
            'n_train':        len(y_train),
        })

    print()
    return pd.DataFrame(results)


def main(csv_path, feature_set='all'):
    print(f"\nLoading: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"{len(df)} rows, {df['participant'].nunique()} participants.")

    # Exclude T2
    df = df[df['task'].isin(['T1','T3'])].copy()
    print(f"After T2 exclusion: {len(df)} rows.")
    print(f"Label balance: {df['label'].value_counts().to_dict()}\n")

    # Select features
    if feature_set == 'geometric':
        feature_cols = [f for f in GEOMETRIC_FEATURES if f in df.columns]
    elif feature_set == 'valence':
        feature_cols = [f for f in VALENCE_FEATURES if f in df.columns]
    else:
        feature_cols = [f for f in ALL_FEATURES if f in df.columns]

    print(f"Feature set: {feature_set} ({len(feature_cols)} features)\n")

    classifiers = get_classifiers()
    all_results = []

    for clf_name, clf in classifiers.items():
        print(f"Running LOSO — {clf_name} ...")
        fold_df = run_loso(df, feature_cols, clf_name, clf)
        all_results.append(fold_df)
        print(f"  Accuracy: {fold_df['accuracy'].mean():.4f} | "
              f"F1: {fold_df['f1'].mean():.4f} | "
              f"Balanced Acc: {fold_df['balanced_acc'].mean():.4f}\n")

    all_df = pd.concat(all_results, ignore_index=True)

    print("=" * 60)
    print("SUMMARY — mean across all LOSO folds")
    print("=" * 60)
    summary = all_df.groupby('classifier').agg(
        Accuracy    =('accuracy',     'mean'),
        F1          =('f1',           'mean'),
        Balanced_Acc=('balanced_acc', 'mean'),
        Std_Acc     =('accuracy',     'std'),
    ).round(4)
    print(summary.to_string())
    print()
    print("Honest baseline to beat: 64.6% (Koceska & Koceski 2021)")

    out_path = csv_path.replace('.csv', f'_loso_{feature_set}_results.csv')
    all_df.to_csv(out_path, index=False)
    print(f"\nPer-fold results saved to: {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv',      required=True)
    parser.add_argument('--features', default='all',
                        choices=['all','geometric','valence'])
    args = parser.parse_args()
    main(args.csv, feature_set=args.features)
