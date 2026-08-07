"""
Train the final XGBoost model on 100% of the labelled training data and
persist it (+ feature list + reference feature stats) for the Streamlit app.
"""
import sys, json
import pandas as pd
import joblib
import xgboost as xgb

sys.path.insert(0, ".")
from fraud_utils import build_provider_features

TRAIN_DIR = "Case Study/Training Data/"

train_labels = pd.read_csv(TRAIN_DIR + "Train-1542865627584.csv")
train_ben    = pd.read_csv(TRAIN_DIR + "Train_Beneficiarydata-1542865627584.csv")
train_inp    = pd.read_csv(TRAIN_DIR + "Train_Inpatientdata-1542865627584.csv")
train_outp   = pd.read_csv(TRAIN_DIR + "Train_Outpatientdata-1542865627584.csv")

train_provider = build_provider_features(train_inp, train_outp, train_ben)
train_provider = train_provider.merge(train_labels, on='Provider', how='left')
train_provider['Target'] = (train_provider['PotentialFraud'] == 'Yes').astype(int)

feature_cols = [c for c in train_provider.columns if c not in ['Provider', 'PotentialFraud', 'Target']]
X = train_provider[feature_cols]
y = train_provider['Target']

scale_pos_weight = (y == 0).sum() / (y == 1).sum()
model = xgb.XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight, eval_metric='auc',
    random_state=42, n_jobs=-1
)
model.fit(X, y)

joblib.dump(model, "model/xgb_fraud_model.pkl")
with open("model/feature_cols.json", "w") as f:
    json.dump(feature_cols, f)

# Reference stats (median per feature) so the app can show how an uploaded
# provider compares to the training population.
train_provider[feature_cols].median().to_json("model/feature_medians.json")

print("Saved model/xgb_fraud_model.pkl")
print("Saved model/feature_cols.json (", len(feature_cols), "features )")
print("Saved model/feature_medians.json")
print("Train AUC (in-sample, informational only):",
      round(__import__('sklearn.metrics', fromlist=['roc_auc_score']).roc_auc_score(y, model.predict_proba(X)[:,1]), 4))
