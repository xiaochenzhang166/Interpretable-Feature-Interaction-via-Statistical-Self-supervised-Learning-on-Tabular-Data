import numpy as np
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime
import shap
import pandas as pd

import sys
# 获取当前时间
current_time = datetime.now()

output_file = "Baseline Outputs for regression - SHAP.txt"
sys.stdout = open(output_file, 'w')
# 打印时间戳5
print(f"Current timestamp: {current_time}")

# SHAP ---------------------------
poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

model = RandomForestRegressor(n_estimators=200, random_state=0)
model.fit(poly_terms_train, train_labels)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(poly_terms_train)
np.save('SHAP_values.npy',shap_values)
shap_importance = np.abs(shap_values).mean(axis=0)
np.save('SHAP_importance.npy',shap_importance)
importance_df = pd.DataFrame({
    'feature': poly_feature_names,
    'importance': shap_importance
}).sort_values('importance', ascending=False)
importance_df.to_csv('SHAP_importance.csv', index=False)

print(importance_df)
#classification_assessment_for_ALOI.assessment(train_selected_poly_vars, train_labels,
                                              #test_selected_poly_vars, test_labels, "SHAP")

sys.stdout.close()
