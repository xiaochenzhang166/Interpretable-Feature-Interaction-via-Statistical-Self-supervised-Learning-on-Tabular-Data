from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from pytorch_tabnet.tab_model import TabNetRegressor
import torch

# 时间戳
current_time = datetime.now()
print(f"Current timestamp: {current_time}")

# === 数据加载 ===
poly_terms_train = np.load('poly_terms_train.npy', allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy', allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

# === 标准化 ===
scaler = StandardScaler().fit(poly_terms_train)
X_train_scaled = scaler.transform(poly_terms_train)
X_test_scaled = scaler.transform(poly_terms_test)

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
