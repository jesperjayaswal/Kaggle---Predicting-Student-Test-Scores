import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("V33: MULTI-MODEL LNN ENSEMBLE")
print("Training 6 LNN variants with different architectures and configurations")
print("="*80)

# Check for TensorFlow
try:
    import tensorflow as tf
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Dense, Input, Embedding, Dropout, LayerNormalization
    from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping
    from tensorflow.keras import layers, activations
    print(f"TensorFlow version: {tf.__version__}")
except ImportError:
    print("\n❌ ERROR: TensorFlow not installed")
    print("Run in conda environment: /Users/Jesper/miniconda3/envs/tf_env/bin/python")
    exit(1)

# Load data
print("\n[1/6] Loading data...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
print(f"Train shape: {train.shape}, Test shape: {test.shape}")

# Load original dataset
orig_path = 'Exam_Score_Prediction.csv'
if not os.path.exists(orig_path):
    print(f"\n❌ ERROR: Original dataset not found at {orig_path}")
    exit(1)

orig = pd.read_csv(orig_path)
print(f"Original dataset shape: {orig.shape}")

# Standardize columns
if 'student_id' in orig.columns:
    orig = orig.set_index('student_id')
elif 'Student_ID' in orig.columns:
    orig = orig.set_index('Student_ID')

if 'Exam_Score' in orig.columns:
    orig = orig.rename(columns={'Exam_Score': 'exam_score'})

orig.columns = [col.lower().replace(' ', '_') for col in orig.columns]
train.columns = [col.lower().replace(' ', '_') for col in train.columns]
test.columns = [col.lower().replace(' ', '_') for col in test.columns]

# Feature Engineering (LNN features)
print("\n[2/6] Feature engineering (LNN solution features)...")

def create_features(df):
    """LNN solution features: formula + cyclical + dual numerical"""
    df = df.copy()

    # Formula feature from LNN
    df['feature_formula'] = (
        5.9051154511950499 * df['study_hours'] +
        0.34540967058057986 * df['class_attendance'] +
        1.423461171860262 * df['sleep_hours'] +
        4.7819
    )

    # Cyclical encoding
    df['study_hours_sin'] = np.sin(2 * np.pi * df['study_hours'] / 12).astype('float32')
    df['class_attendance_sin'] = np.sin(2 * np.pi * df['class_attendance'] / 12).astype('float32')

    # Duplicate numerical features for dual treatment
    for c in ['age', 'study_hours', 'class_attendance', 'sleep_hours']:
        df[f'{c}_num'] = df[c].copy()
        df[f'{c}_cat'] = df[c].copy()

    return df

train = create_features(train)
test = create_features(test)
orig = create_features(orig)

print(f"  Created LNN features")

# Prepare features for LNN
print("\n[3/6] Preparing features for Liquid Neural Network...")

NUMS = ['age_num', 'study_hours_num', 'class_attendance_num', 'sleep_hours_num']
CATS = ['gender', 'course', 'internet_access', 'sleep_quality',
        'study_method', 'facility_rating', 'exam_difficulty',
        'age_cat', 'study_hours_cat', 'class_attendance_cat', 'sleep_hours_cat']
NORM_FEATURES = ['feature_formula', 'study_hours_sin', 'class_attendance_sin']

# Factorize all categorical features
cat_dims = []
for c in CATS:
    combined = pd.concat([train[c], test[c], orig[c]])
    combined, _ = combined.factorize()
    train[c] = combined[:len(train)]
    test[c] = combined[len(train):len(train) + len(test)]
    orig[c] = combined[len(train) + len(test):]
    cat_dims.append(combined.max() + 1)

print(f"  Categorical features: {len(CATS)}")
print(f"  Numerical features: {len(NUMS) + len(NORM_FEATURES)}")

# Prepare data
y_train = train['exam_score'].values
y_test_orig = orig['exam_score'].values if 'exam_score' in orig.columns else None

norm_cols = NUMS + NORM_FEATURES
X_train_norm = train[norm_cols].values
X_test_norm = test[norm_cols].values
X_orig_norm = orig[norm_cols].values

X_train_cat = train[CATS].values
X_test_cat = test[CATS].values
X_orig_cat = orig[CATS].values

print(f"  Train shape: norm={X_train_norm.shape}, cat={X_train_cat.shape}")

# Define Liquid Neural Network
print("\n[4/6] Building Liquid Neural Network architecture...")

class LiquidNeuronImproved(tf.keras.layers.Layer):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.W = layers.Dense(hidden_dim)
        self.U = layers.Dense(hidden_dim)
        self.tau = self.add_weight(shape=(hidden_dim,), initializer="ones", trainable=True)
        self.activation = activations.silu

    def call(self, x, h):
        dx = self.W(x) + self.U(h)
        dh = (-h + self.activation(dx)) / self.tau
        return h + dh

class LiquidNetworkImproved(tf.keras.Model):
    def __init__(self, input_dim, layer_sizes, cat_dims=None, output_dim=1, dropout=0.2):
        super().__init__()
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes)

        self.cat_dims = cat_dims or []
        self.embeddings = [
            layers.Embedding(dim, min(int(np.ceil(np.sqrt(dim))) + 1, 50))
            for dim in self.cat_dims
        ]
        self.embedding_sizes = [min(int(np.ceil(np.sqrt(dim))) + 1, 50) for dim in self.cat_dims]

        self.liquid_layers = []
        self.layer_norms = []

        for i in range(self.num_layers):
            in_dim = input_dim + np.array(self.embedding_sizes).sum() if i == 0 else layer_sizes[i - 1]
            out_dim = layer_sizes[i]
            self.liquid_layers.append(LiquidNeuronImproved(in_dim, out_dim))
            self.layer_norms.append(layers.LayerNormalization())

        self.dropout = layers.Dropout(dropout)
        self.readout = tf.keras.Sequential([layers.Dense(output_dim)])

    def call(self, x, training=False):
        if len(self.embeddings) > 0:
            cat_inputs = tf.cast(x[:, -len(self.embeddings):], tf.int32)
            num_inputs = x[:, :-len(self.embeddings)]

            embedded = [emb(cat_inputs[:, i]) for i, emb in enumerate(self.embeddings)]
            x = tf.concat([num_inputs] + embedded, axis=-1)

        h = None
        for i in range(self.num_layers):
            # Initialize or resize h for current layer size
            if h is None or h.shape[-1] != self.layer_sizes[i]:
                h = tf.zeros((tf.shape(x)[0], self.layer_sizes[i]), dtype=x.dtype)

            residual = x
            h = self.liquid_layers[i](x, h)
            x = h

            if residual.shape == h.shape:
                h = h + residual

            h = self.layer_norms[i](h)
            h = self.dropout(h, training=training)

        output = self.readout(h)
        return tf.squeeze(output, axis=-1)

# Model configurations
MODEL_CONFIGS = [
    {
        'name': 'Model 1: [128, 128, 128]',
        'layer_sizes': [128, 128, 128],
        'dropout': 0.2,
        'lr': 0.0001,
        'batch_size': 512,
        'seed': 42
    },
    {
        'name': 'Model 2: [256, 128, 64]',
        'layer_sizes': [256, 128, 64],
        'dropout': 0.2,
        'lr': 0.0001,
        'batch_size': 512,
        'seed': 123
    },
    {
        'name': 'Model 3: [128, 64, 32]',
        'layer_sizes': [128, 64, 32],
        'dropout': 0.15,
        'lr': 0.0001,
        'batch_size': 512,
        'seed': 456
    },
    {
        'name': 'Model 4: [128, 128, 128]',
        'layer_sizes': [128, 128, 128],
        'dropout': 0.1,
        'lr': 0.0005,
        'batch_size': 512,
        'seed': 789
    },
    {
        'name': 'Model 5: [192, 96, 48]',
        'layer_sizes': [192, 96, 48],
        'dropout': 0.2,
        'lr': 0.0001,
        'batch_size': 1024,
        'seed': 1024
    },
    {
        'name': 'Model 6: [128, 128, 128]',
        'layer_sizes': [128, 128, 128],
        'dropout': 0.25,
        'lr': 0.00005,
        'batch_size': 256,
        'seed': 2048
    }
]

print(f"  Training {len(MODEL_CONFIGS)} LNN variants")

def make_callbacks():
    lr_callback = ReduceLROnPlateau(
        monitor='val_root_mean_squared_error',
        mode='min',
        factor=0.5,
        patience=10,
        verbose=0,
        min_lr=1e-6
    )

    early_stop_cb = EarlyStopping(
        monitor="val_root_mean_squared_error",
        patience=100,
        restore_best_weights=True,
        mode="min",
        verbose=0
    )
    return [lr_callback, early_stop_cb]

# Training
print("\n[5/6] Training multiple LNN models (5-fold CV each)...")

EPOCHS = 100

kf = KFold(n_splits=5, shuffle=True, random_state=42)

all_oofs = []
all_preds = []
model_cv_scores = []

for config_idx, config in enumerate(MODEL_CONFIGS):
    print(f"\n{'='*80}")
    print(f"Training {config['name']} (seed={config['seed']})")
    print(f"{'='*80}")

    tf.random.set_seed(config['seed'])
    np.random.seed(config['seed'])

    oof = np.zeros(len(train))
    pred = np.zeros(len(test))

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train_norm)):
        print(f"  Fold {fold_idx+1}/5", end='... ')

        # Split data
        X_tr_norm, X_val_norm = X_train_norm[train_idx], X_train_norm[val_idx]
        X_tr_cat, X_val_cat = X_train_cat[train_idx], X_train_cat[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        # Add original data
        X_tr_norm = np.vstack([X_tr_norm, X_orig_norm])
        X_tr_cat = np.vstack([X_tr_cat, X_orig_cat])
        y_tr = np.concatenate([y_tr, y_test_orig])

        # Normalize numerical features
        scaler = StandardScaler()
        X_tr_norm_scaled = scaler.fit_transform(X_tr_norm)
        X_val_norm_scaled = scaler.transform(X_val_norm)
        X_test_norm_scaled = scaler.transform(X_test_norm)

        # Combine normalized + categorical
        X_tr = np.hstack([X_tr_norm_scaled, X_tr_cat])
        X_val = np.hstack([X_val_norm_scaled, X_val_cat])
        X_test_combined = np.hstack([X_test_norm_scaled, X_test_cat])

        # Build model
        tf.keras.backend.clear_session()
        model = LiquidNetworkImproved(
            input_dim=X_tr_norm_scaled.shape[1],
            layer_sizes=config['layer_sizes'],
            cat_dims=cat_dims,
            output_dim=1,
            dropout=config['dropout']
        )

        model.compile(
            optimizer=tf.keras.optimizers.Adam(config['lr']),
            loss='mean_squared_error',
            metrics=[tf.keras.metrics.RootMeanSquaredError()]
        )

        # Train
        history = model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            callbacks=make_callbacks(),
            batch_size=config['batch_size'],
            epochs=EPOCHS,
            verbose=0
        )

        # Predict
        oof[val_idx] = model.predict(X_val, batch_size=config['batch_size'], verbose=0).flatten()
        pred += model.predict(X_test_combined, batch_size=config['batch_size'], verbose=0).flatten() / 5

        fold_rmse = np.sqrt(mean_squared_error(y_val, oof[val_idx]))
        print(f"RMSE: {fold_rmse:.4f}")

    cv_rmse = np.sqrt(mean_squared_error(y_train, oof))
    print(f"  {config['name']} CV: {cv_rmse:.4f}")

    all_oofs.append(oof)
    all_preds.append(pred)
    model_cv_scores.append(cv_rmse)

# Ensemble all models
print(f"\n{'='*80}")
print("[6/6] Ensembling all LNN models...")
print(f"{'='*80}")

# Try equal weights and optimized weights
print("\nTesting ensemble strategies:")

# Strategy 1: Equal weights
ensemble_oof_equal = np.mean(all_oofs, axis=0)
ensemble_pred_equal = np.mean(all_preds, axis=0)
cv_equal = np.sqrt(mean_squared_error(y_train, ensemble_oof_equal))
print(f"  Equal weights: {cv_equal:.4f}")

# Strategy 2: Optimized weights (grid search)
best_weights = None
best_cv = float('inf')

print("\n  Searching for optimal weights...")
# Simple grid search over weight combinations
from itertools import product

# For 6 models, we'll use a coarse grid
weight_options = [0.0, 0.5, 1.0, 1.5, 2.0]
best_weights = None

for weights in product(weight_options, repeat=len(MODEL_CONFIGS)):
    if sum(weights) == 0:
        continue

    # Normalize weights
    norm_weights = np.array(weights) / sum(weights)

    # Compute weighted ensemble
    ensemble_oof = sum(w * oof for w, oof in zip(norm_weights, all_oofs))
    cv = np.sqrt(mean_squared_error(y_train, ensemble_oof))

    if cv < best_cv:
        best_cv = cv
        best_weights = norm_weights

print(f"  Optimized weights: {best_cv:.4f}")
print(f"  Weights: {[f'{w:.3f}' for w in best_weights]}")

# Use better strategy
if best_cv < cv_equal:
    print(f"\n✅ Using optimized weights (improvement: {cv_equal - best_cv:+.4f})")
    final_oof = sum(w * oof for w, oof in zip(best_weights, all_oofs))
    final_pred = sum(w * pred for w, pred in zip(best_weights, all_preds))
    final_cv = best_cv
    strategy = 'optimized'
    weights_used = best_weights
else:
    print(f"\n✅ Using equal weights (simpler and equally good)")
    final_oof = ensemble_oof_equal
    final_pred = ensemble_pred_equal
    final_cv = cv_equal
    strategy = 'equal'
    weights_used = [1.0/len(MODEL_CONFIGS)] * len(MODEL_CONFIGS)

# Save results
print(f"\n{'='*80}")
print("SAVING RESULTS")
print(f"{'='*80}")

submission = pd.DataFrame({
    'id': test['id'],
    'exam_score': final_pred
})
submission.to_csv('submission_v33.csv', index=False)
print("✅ Saved: submission_v33.csv")

pd.DataFrame({'v33_oof': final_oof}).to_csv('v33_oof.csv', index=False)
print("✅ Saved: v33_oof.csv")

results = {
    'version': 'v33',
    'description': 'Multi-model LNN ensemble (6 variants)',
    'num_models': len(MODEL_CONFIGS),
    'model_configs': MODEL_CONFIGS,
    'individual_cv_scores': [float(cv) for cv in model_cv_scores],
    'ensemble_strategy': strategy,
    'ensemble_weights': [float(w) for w in weights_used],
    'cv_score': float(final_cv),
    'equal_weight_cv': float(cv_equal),
    'improvement_vs_v31': float(8.6233 - final_cv),
    'improvement_vs_v32': float(8.6069 - final_cv)
}

with open('v33_results.json', 'w') as f:
    json.dump(results, f, indent=2)
print("✅ Saved: v33_results.json")

# Summary
print(f"\n{'='*80}")
print("V33 RESULTS SUMMARY")
print(f"{'='*80}")

print("\nIndividual Model CV Scores:")
for i, (config, cv) in enumerate(zip(MODEL_CONFIGS, model_cv_scores)):
    print(f"  {i+1}. {config['name']}: {cv:.4f}")

print(f"\nEnsemble Results:")
print(f"  Strategy: {strategy}")
print(f"  V33 CV Score: {final_cv:.4f}")
print(f"  V32 CV Score: 8.6069")
print(f"  V31 CV Score: 8.6233")

print(f"\nImprovement:")
print(f"  vs V32: {8.6069 - final_cv:+.4f}")
print(f"  vs V31: {8.6233 - final_cv:+.4f}")

if final_cv < 8.6069:
    print(f"\n✅ V33 is BETTER than V32 by {8.6069 - final_cv:.4f} RMSE!")
elif final_cv < 8.6233:
    print(f"\n⚠️  V33 is better than V31 but not better than V32")
else:
    print(f"\n❌ V33 did not improve over V32")

# Kaggle prediction
v32_kaggle = 8.56247
v32_gap = v32_kaggle - 8.6069  # -0.04443

print(f"\n{'='*80}")
print("KAGGLE PREDICTION")
print(f"{'='*80}")
print(f"V32 CV→Kaggle gap: {v32_gap:.5f}")
print(f"Expected V33 Kaggle: ~{final_cv + v32_gap:.5f}")
print(f"Expected improvement over V32: {v32_kaggle - (final_cv + v32_gap):+.5f}")

print(f"\n{'='*80}")
print("NEXT STEPS")
print(f"{'='*80}")
print("1. Submit to Kaggle: submission_v33.csv")
print(f"2. Expected Kaggle score: ~{final_cv + v32_gap:.5f}")
print("3. If V33 improves:")
print("   - Try V34: Stacking with meta-learner")
print("   - Try V35: LNN hyperparameter optimization")
print("4. If V33 plateaus:")
print("   - Try different feature engineering")
print("   - Try TabTransformer or other architectures")
print(f"{'='*80}")
