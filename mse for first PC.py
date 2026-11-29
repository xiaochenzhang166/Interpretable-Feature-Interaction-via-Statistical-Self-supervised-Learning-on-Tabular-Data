#PARAMETERS:
kernel_list = ["cosine", "rbf", "sigmoid"]
max_PC_list = [1, 2, 3, 50]
k_list = [1, 2, 5, 10, 20, 50, 100, 150]
repeat_index = 1

import numpy as np
import pandas as pd
import pickle
from kPCATools.first_PC_mse import reconstruct_error

# 读取训练数据
train_variables = np.load("variables_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)

reconst_results = []
coef_results = []

for kernel in kernel_list:
    filename = f'KPCA_decomposor_{kernel}.pkl'
    with open(filename, 'rb') as file:
        kpca = pickle.load(file)
    filename = f"training_KPC_matrix_{kernel}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    filename = f"kPCA_{kernel}_eigenvalues.npy"
    eigenvalues = np.load(filename, allow_pickle=True)

    for max_PC in max_PC_list:
        # 依据分数确定indices
        for k in k_list:
            weighted_indices_output = f"{kernel}-{max_PC}-{k}-weighted-indices.npy"
            weighted_indices = np.load(weighted_indices_output, allow_pickle=True)
            (weighted_train_mse, weighted_test_mse,
             train_coef, test_coef) = reconstruct_error(
                kpca, weighted_indices, poly_terms_train, poly_terms_test,
                train_kPC, test_kPC, train_variables, test_variables
            )
            reconst_results.append({
                'method': f"{kernel}-{max_PC}-{k}",
                'weighted_train_mse': weighted_train_mse,
                'weighted_test_mse': weighted_test_mse})
            coef_results.append({
                'method': f"{kernel}-{max_PC}-{k}",
                'train_coef': train_coef,
                'test_coef': test_coef
            })
            print(f"{kernel}-{max_PC}-{k} dataframe finished")

reconst_results_df = pd.DataFrame(reconst_results)
csv_filename = f"MSE for fitting first PC for iFeSyn-{repeat_index}.csv"
reconst_results_df.to_csv(csv_filename, index=False)

coef_results_df = pd.DataFrame(coef_results)
csv_filename = f"coef for fitted first PC for iFeSyn-{repeat_index}.csv"
coef_results_df.to_csv(csv_filename, index=False)
