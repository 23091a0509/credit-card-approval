"""
Credit Card Approval Prediction - Full ML Pipeline
Epic 2: Data Analysis & Visualization
Epic 3: Data Preprocessing
Epic 4: Model Building
"""
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, 'data', 'raw')
DATA_PROC = os.path.join(BASE_DIR, 'data', 'processed')
MODEL_DIR = os.path.join(BASE_DIR, 'model')
PLOT_DIR = os.path.join(BASE_DIR, 'static')
os.makedirs(DATA_PROC, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

print("="*60)
print("EPIC 2: DATA ANALYSIS & VISUALIZATION")
print("="*60)

app = pd.read_csv(os.path.join(DATA_RAW, 'application_record.csv'))
cred = pd.read_csv(os.path.join(DATA_RAW, 'credit_record.csv'))

print(f"\nApplication Records: {app.shape}")
print(f"Credit Records: {cred.shape}")
print("\nApplicant Columns:", app.columns.tolist())
print("\nFirst 5 rows:")
print(app.head())
print("\nData Types:")
print(app.dtypes)
print("\nDescriptive Statistics:")
print(app.describe(include='all').transpose())

print("\n--- Univariate Analysis ---")
for col in app.select_dtypes(include='object').columns:
    print(f"\n{col}:")
    print(app[col].value_counts())

print("\n--- Check Missing Values ---")
print(app.isnull().sum())
print(cred.isnull().sum())

print("\n" + "="*60)
print("EPIC 3: DATA PREPROCESSING")
print("="*60)

print("\n--- Remove Duplicates ---")
app_before = len(app)
app = app.drop_duplicates()
print(f"Dropped {app_before - len(app)} duplicate rows from application_record")
cred_before = len(cred)
cred = cred.drop_duplicates()
print(f"Dropped {cred_before - len(cred)} duplicate rows from credit_record")

print("\n--- Handle Missing Values ---")
app['OCCUPATION_TYPE'] = app['OCCUPATION_TYPE'].fillna('Unknown')
print("Filled missing OCCUPATION_TYPE with 'Unknown'")

print("\n--- Create Target Variable from Credit Record ---")
def create_target(cred_df):
    latest = cred_df.sort_values('MONTHS_BALANCE', ascending=False).groupby('ID').first().reset_index()
    latest['is_bad'] = latest['STATUS'].apply(lambda x: 1 if str(x) in ['0','1','2','3','4','5'] else 0)
    return latest[['ID', 'is_bad']]

target_df = create_target(cred)
print(f"Target distribution:\n{target_df['is_bad'].value_counts()}")

print("\n--- Merge Datasets ---")
data = app.merge(target_df, on='ID', how='inner')
print(f"Merged data shape: {data.shape}")

print("\n--- Feature Engineering ---")
data['AGE'] = (-data['DAYS_BIRTH'] // 365).astype(int)
data['EMPLOYMENT_DURATION_YEARS'] = (-data['DAYS_EMPLOYED'] // 365).astype(int)
data['EMPLOYMENT_DURATION_YEARS'] = data['EMPLOYMENT_DURATION_YEARS'].clip(0, 60)
data['IS_UNEMPLOYED'] = (data['DAYS_EMPLOYED'] > 0).astype(int)

cred_agg = cred.groupby('ID').agg(
    CREDIT_HISTORY_LENGTH=('MONTHS_BALANCE', 'count'),
    PAST_DUE_COUNT=('STATUS', lambda x: sum(1 for s in x if str(s) in ['1','2','3','4','5']))
).reset_index()
data = data.merge(cred_agg, on='ID', how='left')
data['PAST_DUE_FLAG'] = (data['PAST_DUE_COUNT'] > 0).astype(int)

print(f"Feature-engineered columns: {data.columns.tolist()}")

print("\n--- Encode Categorical Variables ---")
cat_cols = ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'NAME_INCOME_TYPE',
            'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'OCCUPATION_TYPE']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col].astype(str))
    encoders[col] = le

print(f"Encoded {len(cat_cols)} categorical columns")

print("\n--- Select Features and Split ---")
feature_cols = ['CODE_GENDER', 'FLAG_OWN_CAR', 'FLAG_OWN_REALTY', 'CNT_CHILDREN',
                'AMT_INCOME_TOTAL', 'NAME_INCOME_TYPE', 'NAME_EDUCATION_TYPE',
                'NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE', 'FLAG_WORK_PHONE',
                'FLAG_PHONE', 'FLAG_EMAIL', 'OCCUPATION_TYPE', 'CNT_FAM_MEMBERS',
                'AGE', 'EMPLOYMENT_DURATION_YEARS', 'IS_UNEMPLOYED',
                'CREDIT_HISTORY_LENGTH', 'PAST_DUE_COUNT', 'PAST_DUE_FLAG']

X = data[feature_cols].copy()
y = data['is_bad']

print(f"Feature matrix: {X.shape}")
print(f"Target: {y.value_counts().to_dict()}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

print("\n--- Scale Numerical Features ---")
num_cols = ['AMT_INCOME_TOTAL', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS', 'AGE',
            'EMPLOYMENT_DURATION_YEARS', 'CREDIT_HISTORY_LENGTH', 'PAST_DUE_COUNT']
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

print("\n" + "="*60)
print("EPIC 4: MODEL BUILDING")
print("="*60)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss')
}

results = []
best_model = None
best_name = None
best_score = 0

for name, model in models.items():
    print(f"\n--- Training {name} ---")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results.append({'Model': name, 'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-Score': f1})
    print(f"Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    if acc > best_score:
        best_score = acc
        best_model = model
        best_name = name

print(f"\n{'='*60}")
print(f"BEST MODEL: {best_name} (Accuracy: {best_score:.4f})")
print(f"{'='*60}")

results_df = pd.DataFrame(results)
print("\nModel Comparison:")
print(results_df.to_string(index=False))

print(f"\n--- Saving Best Model ({best_name}) ---")
model_path = os.path.join(MODEL_DIR, 'cc_approval_model.pkl')
scaler_path = os.path.join(MODEL_DIR, 'scaler.pkl')
encoders_path = os.path.join(MODEL_DIR, 'encoders.pkl')
features_path = os.path.join(MODEL_DIR, 'feature_cols.pkl')

joblib.dump(best_model, model_path)
joblib.dump(scaler, scaler_path)
joblib.dump(encoders, encoders_path)
joblib.dump(feature_cols, features_path)
print(f"Model saved to {model_path}")

print("\n--- Generating Visualizations ---")
plt.figure(figsize=(10, 6))
colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99']
plt.bar(results_df['Model'], results_df['Accuracy'], color=colors)
plt.title('Model Accuracy Comparison', fontsize=16)
plt.ylabel('Accuracy')
plt.ylim(0, 1)
for i, v in enumerate(results_df['Accuracy']):
    plt.text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'accuracy_comparison.png'), dpi=150)
plt.close()
print("Saved accuracy comparison plot")

y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Approved', 'Rejected'], yticklabels=['Approved', 'Rejected'])
plt.title(f'Confusion Matrix - {best_name}', fontsize=14)
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, 'confusion_matrix.png'), dpi=150)
plt.close()
print("Saved confusion matrix plot")

plt.figure(figsize=(12, 8))
feat_importances = None
if hasattr(best_model, 'feature_importances_'):
    feat_importances = best_model.feature_importances_
elif hasattr(best_model, 'coef_'):
    feat_importances = np.abs(best_model.coef_[0])

if feat_importances is not None:
    indices = np.argsort(feat_importances)[-15:]
    plt.barh(range(len(indices)), feat_importances[indices], color='steelblue')
    plt.yticks(range(len(indices)), [feature_cols[i] for i in indices])
    plt.xlabel('Importance')
    plt.title(f'Top 15 Feature Importances - {best_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, 'feature_importance.png'), dpi=150)
    plt.close()
    print("Saved feature importance plot")

print("\n" + "="*60)
print("PIPELINE COMPLETE")
print("="*60)
print(f"Best model: {best_name}")
print(f"Test Accuracy: {best_score:.4f}")
print(f"Model saved at: {model_path}")
