import pandas as pd
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import train_test_split,cross_val_score,GridSearchCV,cross_val_predict,StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score,precision_recall_curve,confusion_matrix,classification_report
from features import add_engineered_features
from sklearn.pipeline import make_pipeline,Pipeline
from sklearn.impute import SimpleImputer
import shap
import numpy as np
import joblib

df = pd.read_csv("data/creditcard.csv").drop(columns=["transaction_id"])
df = add_engineered_features(df)

X = df.drop(columns=["is_fraud"])
y = df["is_fraud"]

print("Class distribution:")
print(y.value_counts())

num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
preprocessor = ColumnTransformer(
    transformers=[
        ("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),num_cols),
        ("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore",sparse_output=False)),cat_cols)
],verbose_feature_names_out=False)

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

base_pipeline = Pipeline([
    ("preprocessor",preprocessor),
    ("classifier",LogisticRegression(max_iter=1000,random_state=42))
])

param_grid = {
    "classifier__C":[0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
    "classifier__l1_ratio" : [0.0, 1.0],
    "classifier__solver": ["liblinear"]
}
cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
grid = GridSearchCV(
    estimator=base_pipeline,
    param_grid=param_grid,
    scoring="average_precision",
    cv=cv
)
grid.fit(X_train,y_train)
best_pipeline = grid.best_estimator_

train_probability = cross_val_predict(
    best_pipeline,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba"
)[:,1]
precisions,recalls,thresholds = precision_recall_curve(y_train,train_probability)
f1_score = (2*(precisions * recalls) / (precisions + recalls) + 1e-8)
best_threashold = thresholds[np.argmax(f1_score)]

print(f"Best parameters:\n{grid.best_params_}")
print(f"Selected threashold : {best_threashold:.4f}")
print(f"Best 5-fold CV PR-AUC : {grid.best_score_:.4f}")

y_probs = best_pipeline.predict_proba(X_test)[:,1]
test_pr_auc = average_precision_score(y_test,y_probs)
print(f"Test PR-AUC : {test_pr_auc:.4f}")

y_pred = (y_probs >= best_threashold).astype(int)
print("Classification Report\n",classification_report(y_test,y_pred))
print(f"Confusion Matrix\n{confusion_matrix(y_test,y_pred)}")

preprocessor_fitted = best_pipeline.named_steps["preprocessor"]
lr_model = best_pipeline.named_steps["classifier"]
feature_names = preprocessor_fitted.get_feature_names_out()

X_train_transformed = preprocessor_fitted.transform(X_train)
explainer = shap.LinearExplainer(lr_model,X_train_transformed)

artifact = {
    "pipeline":best_pipeline,
    "threshold":float(best_threashold),
    "feature_names":feature_names,
    "explainer":explainer,
    "default_row":X_train.median(numeric_only=True).to_dict(),
    "default_cats":X_train.mode().iloc[0].to_dict()
}
joblib.dump(artifact,"fraud_artifact.joblib")
print("done")