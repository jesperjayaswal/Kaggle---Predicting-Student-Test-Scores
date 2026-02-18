import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("V33: STACKING ENSEMBLE")
print("Combining V31 (LNN), V30 (GBM), V32 (LNN+GBM) with meta-learner")
print("="*80)

# Load OOF predictions
print("\n[1/4] Loading OOF predictions from previous versions...")

try:
    v31_oof = pd.read_csv('v31_oof.csv')['v31_oof'].values
    print(f"✅ V31 OOF loaded: {v31_oof.shape}")
except FileNotFoundError:
    print("❌ ERROR: v31_oof.csv not found")
    exit(1)

try:
    v30_oof = pd.read_csv('v30_oof.csv')['v30_oof'].values
    print(f"✅ V30 OOF loaded: {v30_oof.shape}")
except FileNotFoundError:
    print("❌ ERROR: v30_oof.csv not found")
    exit(1)

try:
    v32_oof = pd.read_csv('v32_oof.csv')['v32_oof'].values
    print(f"✅ V32 OOF loaded: {v32_oof.shape}")
except FileNotFoundError:
    print("❌ ERROR: v32_oof.csv not found")
    exit(1)

# Load test predictions
print("\n[2/4] Loading test predictions...")

if os.path.exists('submission_v31_lnn.csv'):
    v31_test = pd.read_csv('submission_v31_lnn.csv')['exam_score'].values
else:
    v31_test = pd.read_csv('submission_v31.csv')['exam_score'].values
print(f"✅ V31 test: {v31_test.shape}")

v30_test = pd.read_csv('submission_v30.csv')['exam_score'].values
print(f"✅ V30 test: {v30_test.shape}")

v32_test = pd.read_csv('submission_v32.csv')['exam_score'].values
print(f"✅ V32 test: {v32_test.shape}")

test_df = pd.read_csv('submission_v32.csv')[['id']]  # Get IDs

# Load targets
train = pd.read_csv('train.csv')
train.columns = [col.lower().replace(' ', '_') for col in train.columns]
y_train = train['exam_score'].values

print(f"\nData shapes:")
print(f"  OOF predictions: {v31_oof.shape}")
print(f"  Test predictions: {v31_test.shape}")
print(f"  Targets: {y_train.shape}")

# Check individual model performance
print("\n[3/4] Individual model CV scores:")
v31_cv = np.sqrt(mean_squared_error(y_train, v31_oof))
v30_cv = np.sqrt(mean_squared_error(y_train, v30_oof))
v32_cv = np.sqrt(mean_squared_error(y_train, v32_oof))
print(f"  V31 (LNN): {v31_cv:.4f}")
print(f"  V30 (GBM): {v30_cv:.4f}")
print(f"  V32 (Ensemble): {v32_cv:.4f}")

# Create feature matrix for stacking
X_stack = np.column_stack([v31_oof, v30_oof, v32_oof])
X_test_stack = np.column_stack([v31_test, v30_test, v32_test])

print(f"\nStacking features:")
print(f"  Training: {X_stack.shape}")
print(f"  Test: {X_test_stack.shape}")

# Train meta-learner with CV
print("\n[4/4] Training meta-learner (Ridge regression)...")

kf = KFold(n_splits=5, shuffle=True, random_state=42)
meta_oof = np.zeros(len(y_train))
meta_test = np.zeros(len(v31_test))

alphas_to_try = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
best_alpha = None
best_cv = float('inf')

print("\nSearching for best Ridge alpha...")
for alpha in alphas_to_try:
    oof_temp = np.zeros(len(y_train))

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_stack)):
        X_tr, X_val = X_stack[train_idx], X_stack[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        model = Ridge(alpha=alpha)
        model.fit(X_tr, y_tr)

        oof_temp[val_idx] = model.predict(X_val)

    cv_score = np.sqrt(mean_squared_error(y_train, oof_temp))

    if cv_score < best_cv:
        best_cv = cv_score
        best_alpha = alpha

    print(f"  alpha={alpha:7.3f}: CV={cv_score:.6f}")

print(f"\n✅ Best alpha: {best_alpha} with CV={best_cv:.6f}")

# Train final meta-learner with best alpha
print("\nTraining final meta-learner with 5-fold CV...")
for fold, (train_idx, val_idx) in enumerate(kf.split(X_stack)):
    print(f"  Fold {fold+1}/5", end='... ')

    X_tr, X_val = X_stack[train_idx], X_stack[val_idx]
    y_tr, y_val = y_train[train_idx], y_train[val_idx]

    model = Ridge(alpha=best_alpha)
    model.fit(X_tr, y_tr)

    meta_oof[val_idx] = model.predict(X_val)
    meta_test += model.predict(X_test_stack) / 5

    fold_rmse = np.sqrt(mean_squared_error(y_val, meta_oof[val_idx]))
    print(f"RMSE: {fold_rmse:.4f}")

final_cv = np.sqrt(mean_squared_error(y_train, meta_oof))
print(f"\nV33 Stacking CV: {final_cv:.4f}")

# Analyze meta-learner weights
print("\n" + "="*80)
print("META-LEARNER ANALYSIS")
print("="*80)

# Train on full data to see final weights
final_model = Ridge(alpha=best_alpha)
final_model.fit(X_stack, y_train)

print(f"\nMeta-learner weights (Ridge alpha={best_alpha}):")
print(f"  V31 (LNN):      {final_model.coef_[0]:+.6f}")
print(f"  V30 (GBM):      {final_model.coef_[1]:+.6f}")
print(f"  V32 (Ensemble): {final_model.coef_[2]:+.6f}")
print(f"  Intercept:      {final_model.intercept_:+.6f}")

weight_sum = np.abs(final_model.coef_).sum()
print(f"\nNormalized weights (as percentages):")
print(f"  V31 (LNN):      {np.abs(final_model.coef_[0])/weight_sum*100:.1f}%")
print(f"  V30 (GBM):      {np.abs(final_model.coef_[1])/weight_sum*100:.1f}%")
print(f"  V32 (Ensemble): {np.abs(final_model.coef_[2])/weight_sum*100:.1f}%")

# Save results
print("\n" + "="*80)
print("SAVING RESULTS")
print("="*80)

submission = pd.DataFrame({
    'id': test_df['id'],
    'exam_score': meta_test
})
submission.to_csv('submission_v33.csv', index=False)
print("✅ Saved: submission_v33.csv")

pd.DataFrame({'v33_oof': meta_oof}).to_csv('v33_oof.csv', index=False)
print("✅ Saved: v33_oof.csv")

results = {
    'version': 'v33',
    'description': 'Stacking ensemble with Ridge meta-learner',
    'base_models': ['V31 (LNN)', 'V30 (GBM)', 'V32 (LNN+GBM)'],
    'meta_learner': 'Ridge',
    'ridge_alpha': float(best_alpha),
    'meta_weights': {
        'v31': float(final_model.coef_[0]),
        'v30': float(final_model.coef_[1]),
        'v32': float(final_model.coef_[2]),
        'intercept': float(final_model.intercept_)
    },
    'cv_score': float(final_cv),
    'base_model_cvs': {
        'v31': float(v31_cv),
        'v30': float(v30_cv),
        'v32': float(v32_cv)
    },
    'improvement_vs_v32': float(v32_cv - final_cv),
    'improvement_vs_v31': float(v31_cv - final_cv)
}

with open('v33_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("✅ Saved: v33_results.json")

# Summary
print("\n" + "="*80)
print("V33 STACKING RESULTS SUMMARY")
print("="*80)

print(f"\nBase Model CV Scores:")
print(f"  V31 (LNN):      {v31_cv:.4f}")
print(f"  V30 (GBM):      {v30_cv:.4f}")
print(f"  V32 (Ensemble): {v32_cv:.4f}")

print(f"\nV33 Stacking CV: {final_cv:.4f}")

print(f"\nImprovement:")
print(f"  vs V32: {v32_cv - final_cv:+.4f}")
print(f"  vs V31: {v31_cv - final_cv:+.4f}")

if final_cv < v32_cv:
    print(f"\n✅ V33 BEATS V32 by {v32_cv - final_cv:.4f}!")
elif final_cv < v31_cv:
    print(f"\n⚠️  V33 is better than V31 but not V32")
else:
    print(f"\n⚠️  V33 did not improve over best base model")

# Kaggle prediction
v32_kaggle = 8.56247
v32_gap = v32_kaggle - v32_cv  # -0.04443

print(f"\n" + "="*80)
print("KAGGLE PREDICTION")
print("="*80)
print(f"V32 CV→Kaggle gap: {v32_gap:.5f}")
print(f"Expected V33 Kaggle: ~{final_cv + v32_gap:.5f}")
print(f"Expected improvement over V32 (8.56247): {v32_kaggle - (final_cv + v32_gap):+.5f}")

print("\n" + "="*80)
print("NEXT STEPS")
print("="*80)
print("1. Submit to Kaggle: submission_v33.csv")
print(f"2. Expected score: ~{final_cv + v32_gap:.5f}")
print("3. If V33 improves, stacking is working!")
print("4. Consider V34: Add more diverse base models")
print("="*80)
