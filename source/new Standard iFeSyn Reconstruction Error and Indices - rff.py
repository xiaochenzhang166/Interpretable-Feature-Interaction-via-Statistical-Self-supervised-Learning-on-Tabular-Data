#PARAMETERS:
kernel_list = ["rff"]
max_PC_list = [1, 2, 3, 50]
k_list = [1, 2, 5, 10, 20, 50, 100, 150]
repeat_index = 1

import numpy as np
import pandas as pd
import pickle
from kPCATools.NEW_reconstruct import reconstruct_error
from datetime import datetime

# 读取训练数据
train_variables = np.load("variables_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)

reconst_results = []

for kernel in kernel_list:
    filename = f"training_KPC_matrix_{kernel}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    filename = f"kPCA_{kernel}_eigenvalues.npy"
    eigenvalues = np.load(filename, allow_pickle=True)
    W_matrix = pd.read_csv(f'W stats-lsm {kernel} top.csv').values.T[1:,:]

    for max_PC in max_PC_list:
        # 计算加权和不加权的分数
        weighted_scores = np.zeros(len(poly_feature_names))
        average_scores = np.zeros(len(poly_feature_names))
        for term in range(len(poly_feature_names)):
            weighted_score = 0
            average_score = 0
            for PC in range(max_PC):
                weighted_score += eigenvalues[PC] * W_matrix[PC, term]
                average_score += W_matrix[PC, term]
            weighted_scores[term] = weighted_score
            average_scores[term] = average_score

        # 依据分数确定indices
        for k in k_list:
            weighted_indices = np.argsort(weighted_scores)[-k:]
            average_indices = np.argsort(average_scores)[-k:]

            weighted_indices_output = f"{kernel}-{max_PC}-{k}-weighted-indices.npy"
            np.save(weighted_indices_output, weighted_indices, allow_pickle=True)
            average_indices_output = f"{kernel}-{max_PC}-{k}-average-indices.npy"
            np.save(average_indices_output, average_indices, allow_pickle=True)
            print(f"{kernel}-{max_PC}-{k} indices saving finished")
            print(f"{kernel}-{max_PC}-{k} dataframe finished")


