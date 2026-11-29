import numpy as np
from sklearn.decomposition import SparsePCA
from kPCATools import reconstructionError, regression_assessment

# === 数据加载 ===
poly_terms_train = np.load('poly_terms_train.npy', allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy', allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

# poly PCA ==============================================
spca = SparsePCA()
train_PC = spca.fit_transform(poly_terms_train)
test_PC = spca.transform(poly_terms_test)
reconstructed_train_variables = spca.inverse_transform(train_PC)
reconstructionError.reconstructionError(reconstructed_train_variables, poly_terms_train)
regression_assessment.assessment(train_PC, train_labels, test_PC, test_labels, "poly PCA")

# SHAP=================================================
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import shap
import pandas as pd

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

# LIME ==============================
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from lime.lime_tabular import LimeTabularExplainer
from collections import defaultdict

# === 标准化 ===
scaler = StandardScaler().fit(poly_terms_train)
X_train_scaled = scaler.transform(poly_terms_train)
X_test_scaled = scaler.transform(poly_terms_test)

# === 模型训练 ===
model = RandomForestRegressor(random_state=0)
model.fit(X_train_scaled, train_labels)

# === LIME 解释器 ===
explainer = LimeTabularExplainer(
    training_data=X_train_scaled,
    feature_names=poly_feature_names,
    mode='regression',
    discretize_continuous=False
)

# === 特征重要性统计 ===
feature_scores = defaultdict(float)
feature_counts = defaultdict(int)

for i in np.random.choice(len(X_train_scaled), size=50, replace=False):
    x_instance = X_train_scaled[i]
    exp = explainer.explain_instance(
        data_row=x_instance,
        predict_fn=model.predict,
        num_features=X_train_scaled.shape[1]
    )
    for feature_name, weight in exp.as_list():
        feature_scores[feature_name] += abs(weight)
        feature_counts[feature_name] += 1

# 平均重要性
lime_importance = {k: feature_scores[k] / feature_counts[k] for k in feature_scores}
# === 构建 DataFrame ===
importance_df = pd.DataFrame({
    'feature': poly_feature_names,
    'importance': [lime_importance.get(f, 0) for f in poly_feature_names]
}).sort_values('feature', ascending=False)
# 保存结果
np.save('LIME_importance.npy', lime_importance)
importance_df.to_csv('LIME_importance.csv', index=False)


# TabNet ===============================
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pytorch_tabnet.tab_model import TabNetRegressor
import torch

# 时间戳
current_time = datetime.now()
print(f"Current timestamp: {current_time}")

tabnet = TabNetRegressor(
    n_d=8,                 # 解码器维度
    n_a=8,                 # 注意力维度
    n_steps=3,             # 决策步骤数量
    gamma=1.3,             # 特征重用惩罚系数
    lambda_sparse=1e-3,    # 稀疏性正则项
    optimizer_fn=torch.optim.Adam,
    optimizer_params=dict(lr=2e-2),
    mask_type='sparsemax'  # 特征mask的稀疏激活函数
)

tabnet.fit(
    X_train=X_train_scaled, y_train=train_labels.reshape(-1, 1),
    eval_set=[(X_train_scaled, train_labels.reshape(-1, 1)), (X_test_scaled, test_labels.reshape(-1, 1))], # 回归
    eval_name=['train', 'test'],
    eval_metric=['rmse'],     # 可选：'mae', 'r2', 'rmse', 'mse' 等
    max_epochs=100,
    patience=10,              # 早停
    batch_size=1024,
    virtual_batch_size=128,
    num_workers=0,
    drop_last=False
)

# === 构建 DataFrame ===
tabnet_importance = tabnet.feature_importances_

importance_df = pd.DataFrame({
    'feature': poly_feature_names,
    'importance': tabnet_importance
}).sort_values('feature', ascending=False)

# 保存结果
np.save('TabNet_importance.npy', tabnet_importance)
importance_df.to_csv('TabNet_importance.csv', index=False)
print(importance_df.head(20))
