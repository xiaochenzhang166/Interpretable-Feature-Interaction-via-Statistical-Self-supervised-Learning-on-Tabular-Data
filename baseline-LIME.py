from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from lime.lime_tabular import LimeTabularExplainer
from collections import defaultdict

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
print(importance_df.head(20))
