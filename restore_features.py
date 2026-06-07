"""
restore_features.py
Reverses baseline normalization by adding T1 mean back to T2/T3 rows.
Run: python restore_features.py
"""
import pandas as pd
import numpy as np

df = pd.read_csv(r'C:\ML\StressDetection\master_features.csv')

features = [
    'EAR_mean','EAR_std','EAR_min','EAR_max','EAR_range',
    'blink_mean','blink_std','blink_min','blink_max','blink_range',
    'gaze_mean','gaze_std','gaze_min','gaze_max','gaze_range',
    'brow_mean','brow_std','brow_min','brow_max','brow_range',
    'lip_mean','lip_std','lip_min','lip_max','lip_range',
    'valence_mean','valence_std','valence_min','valence_max'
]

df_out = df.copy()

for pid in df['participant'].unique():
    t1_rows  = df[(df['participant']==pid) & (df['task']=='T1')]
    t1_means = t1_rows[features].mean()
    mask     = (df['participant']==pid) & (df['task'].isin(['T2','T3']))
    df_out.loc[mask, features] = df.loc[mask, features].values + t1_means.values

out_path = r'C:\ML\StressDetection\master_features_restored.csv'
df_out.to_csv(out_path, index=False)
print(f'Saved to {out_path}')

# Sanity check
print('\n--- Participant 1 T1 (should be raw, ~630 gaze) ---')
print(df_out[(df_out['participant']==1) & (df_out['task']=='T1')][['task','EAR_mean','gaze_mean','brow_mean']].head(5).to_string())
print('\n--- Participant 1 T3 (should now match T1 range) ---')
print(df_out[(df_out['participant']==1) & (df_out['task']=='T3')][['task','EAR_mean','gaze_mean','brow_mean']].head(5).to_string())
