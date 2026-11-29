from datetime import datetime
import numpy as np
import pandas as pd
from kPCATools import regression_assessment

# 时间戳
current_time = datetime.now()
print(f"Current timestamp: {current_time}")

# === 数据加载 ===
poly_terms_train = np.load('poly_terms_train.npy', allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy', allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)


k_list = [10, 20, 50, 100, 150]
method_list = ['LIME','TabNet','SHAP']

for method in method_list:
    importance_df = pd.read_csv(f'{method}_importance.csv')
    importance_df = importance_df.sort_values('importance', ascending=False).reset_index(drop=True)
    for k in k_list:
        # Step 1: 取出 importance 最大的前 k 个特征名
        topk_feature_names = importance_df['feature'].iloc[:k].values

        # Step 2: 找到这些特征在 poly_feature_names 中对应的列索引
        # np.isin 可以快速找到布尔掩码
        mask = np.isin(poly_feature_names, topk_feature_names)
        selected_indices = np.where(mask)[0]

        # Step 3: 从 poly_terms_train 中提取对应列
        poly_terms_train_topk = poly_terms_train[:, selected_indices]
        poly_terms_test_topk = poly_terms_test[:,selected_indices]

        regression_assessment.assessment(poly_terms_train_topk, train_labels,
                                         poly_terms_test_topk, test_labels, f"{method}_{k}")

        # Step 4:（可选）创建一个对应的新特征名数组
        #print(f"原始特征矩阵形状: {poly_terms_train.shape}")
        #print(f"筛选后前{k}个特征矩阵形状: {poly_terms_train_topk.shape}")
        #poly_feature_names_topk = poly_feature_names[selected_indices]
        #print("选出的前k个特征名：", poly_feature_names_topk)
