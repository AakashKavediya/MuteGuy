import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from sklearn.feature_selection import VarianceThreshold
import joblib
import warnings
warnings.filterwarnings('ignore')

# ========================
# 1️⃣ Load the dataset
# ========================
df = pd.read_csv("dataset.csv")
print("✅ Dataset loaded. Shape:", df.shape)
print("\nDataset Info:")
print(df.info())
print("\nClass distribution:")
print(df["word"].value_counts())

# Drop timestamp if present
if "timestamp" in df.columns:
    df = df.drop(columns=["timestamp"])

# Check for missing values
print(f"\nMissing values: {df.isnull().sum().sum()}")

# ========================
# 2️⃣ Separate features (X) and target (y)
# ========================
target_col = "word"
X = df.drop(columns=[target_col])
y = df[target_col]

# ========================
# 3️⃣ Feature Engineering & Data Preprocessing
# ========================
selector = VarianceThreshold(threshold=0.01)
X = selector.fit_transform(X)
print(f"✅ Features after variance threshold: {X.shape[1]}")

# ========================
# 4️⃣ Encode labels
# ========================
le = LabelEncoder()
y_encoded = le.fit_transform(y)
print(f"✅ Encoded {len(le.classes_)} classes: {list(le.classes_)}")

# ========================
# 5️⃣ Train/Test Split with stratification
# ========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print(f"✅ Training set: {X_train.shape}, Test set: {X_test.shape}")

# ========================
# 6️⃣ XGBoost Model (with optional hyperparameter tuning)
# ========================
# Optional hyperparameter tuning function
def tune_xgboost(X_train, y_train):
    from sklearn.model_selection import RandomizedSearchCV
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [4, 6, 8],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.8, 0.9, 1.0],
        'colsample_bytree': [0.8, 0.9, 1.0]
    }
    xgb = XGBClassifier(random_state=42, eval_metric='mlogloss', use_label_encoder=False)
    grid_search = RandomizedSearchCV(
        xgb, param_grid, n_iter=20, cv=3, scoring='accuracy',
        random_state=42, n_jobs=-1, verbose=1
    )
    grid_search.fit(X_train, y_train)
    print(f"🎯 Best parameters: {grid_search.best_params_}")
    print(f"🎯 Best CV score: {grid_search.best_score_:.4f}")
    return grid_search.best_estimator_

# Uncomment to perform hyperparameter tuning
# print("\n🔍 Tuning hyperparameters...")
# model = tune_xgboost(X_train, y_train)

# Predefined XGBoost model (recommended)
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    gamma=0.1,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    eval_metric='mlogloss',
    use_label_encoder=False
)

# ========================
# 7️⃣ Train with Early Stopping
# ========================
print("\n🚀 Training model...")
model.fit(
    X_train, y_train,
    eval_set=[(X_test, y_test)],
    early_stopping_rounds=20,
    verbose=False
)
print("✅ Model training complete!")

# ========================
# 8️⃣ Cross-Validation
# ========================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
print(f"\n📊 Cross-validation scores: {cv_scores}")
print(f"📊 Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# ========================
# 9️⃣ Model Evaluation
# ========================
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")
print(f"🎯 Train Accuracy: {accuracy_score(y_train, model.predict(X_train))*100:.2f}%")
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\n🔢 Confusion Matrix:")
conf_matrix = confusion_matrix(y_test, y_pred)
print(conf_matrix)

# Optional confusion matrix plot
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    plt.figure(figsize=(10, 8))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('confusion_matrix_myreading.png', dpi=300, bbox_inches='tight')
    plt.show()
except ImportError:
    print("ℹ️ Install matplotlib and seaborn for visualization")

# ========================
# 🔟 Feature Importance
# ========================
try:
    importance_df = pd.DataFrame({
        'feature': range(X.shape[1]),
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("\n📊 Top 10 Most Important Features:")
    print(importance_df.head(10))
except Exception as e:
    print(f"ℹ️ Could not generate feature importance: {e}")

# ========================
# 1️⃣1️⃣ Save Model and Encoder
# ========================
import datetime
timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
model_filename = f"myreading_model_v{timestamp}.pkl"
encoder_filename = f"myreading_encoder_v{timestamp}.pkl"

joblib.dump(model, model_filename)
joblib.dump(le, encoder_filename)
joblib.dump(model, "myreading_model_latest.pkl")
joblib.dump(le, "myreading_encoder_latest.pkl")

print(f"\n💾 Saved model as: {model_filename}")
print(f"💾 Saved encoder as: {encoder_filename}")

# ========================
# 1️⃣2️⃣ Predict Example
# ========================
if len(X_test) > 0:
    example = X_test[0].reshape(1, -1)
    pred = model.predict(example)
    pred_proba = model.predict_proba(example)
    pred_word = le.inverse_transform(pred)[0]

    top3_idx = np.argsort(pred_proba[0])[-3:][::-1]
    top3_words = le.inverse_transform(top3_idx)
    top3_probs = pred_proba[0][top3_idx]

    print(f"\n🖐️ Example Prediction:")
    print(f"   Predicted Word: {pred_word} (confidence: {max(pred_proba[0]):.2%})")
    print(f"   Top 3 predictions:")
    for i, (word, prob) in enumerate(zip(top3_words, top3_probs)):
        print(f"   {i+1}. {word}: {prob:.2%}")

# ========================
# 1️⃣3️⃣ Summary
# ========================
print(f"\n{'='*50}")
print("🎉 MODEL TRAINING COMPLETE!")
print(f"{'='*50}")
print(f"📈 CV Accuracy: {cv_scores.mean():.2%}")
print(f"🎯 Test Accuracy: {acc:.2%}")
print(f"📊 Classes: {len(le.classes_)}")
print(f"🔢 Training Samples: {X_train.shape[0]}")
print(f"🔢 Test Samples: {X_test.shape[0]}")
print(f"💾 Model Saved: {model_filename}")
print(f"{'='*50}")
