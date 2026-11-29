#PARAMETERS:
max_PC = 50

import numpy as np
import pandas as pd
import pickle
from knockpy import KnockoffFilter
from sklearn.decomposition import KernelPCA
from kPCATools import reconstructionError
from kPCATools import save_selected_poly_terms
from kPCATools.regression_assessment import assessment
import sys
from datetime import datetime
# 获取当前时间
current_time = datetime.now()
# 读取训练数据
train_variables = np.load("variables_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_labels = np.load('labels_train.npy', allow_pickle=True)
test_labels = np.load('labels_test.npy', allow_pickle=True)

# For Loop for different kernels =====================
kernels = ["cosine", "rbf", "sigmoid"]
for kernel in kernels:
    kpca = KernelPCA(kernel=kernel, n_components=max_PC, fit_inverse_transform=True)
    train_kPC = kpca.fit_transform(train_variables)
    test_kPC = kpca.transform(test_variables)
    filename = f"KPCA_decomposor_{kernel}.pkl"
    with open(filename, 'wb') as f:
        pickle.dump(kpca, f)
    filename = f"training_KPC_matrix_{kernel}.npy"
    np.save(filename, train_kPC, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel}.npy"
    np.save(filename, test_kPC, allow_pickle=True)

    output_file = f"kPCA_{kernel}_eigenvalues.txt"
    sys.stdout = open(output_file, 'w')
    # 打印时间戳
    print(f"Current timestamp: {current_time}")
    print(f"eigenvalues of {kernel} kernel PCA:\n")
    eigenvalues = kpca.eigenvalues_
    print(eigenvalues)
    sys.stdout.close()
    output_file = f"kPCA_{kernel}_eigenvalues.npy"
    np.save(output_file, eigenvalues, allow_pickle=True)

    # Select by W statistics ----------------------
    method = f"{kernel} top"
    W_matrix = [] # W matrix is a list.
    max_PC = train_kPC.shape[1]

    # 逐个对主成分进行多项式回归，以求出W统计量
    for PC in range(max_PC):
        principalComponent = train_kPC[:, PC]

        # 用Knockoff filter筛选多项式的项
        kfilter = KnockoffFilter(
            ksampler='gaussian',
            fstat='lsm',
        )
        testing_rejections, W = kfilter.forward(
            X=poly_terms_train,
            y=principalComponent,
            fdr=0.1  # desired level of false discovery rate control
        )
        # W is an array.
        W_matrix.append(W.tolist())
    W_matrix = np.array(W_matrix)
    max_PC = W_matrix.shape[0]
    np.save(f'W stats-lsm {method}.npy', W_matrix, allow_pickle=True)
    W_df = pd.DataFrame(W_matrix.T, columns=range(1, max_PC+1), index=poly_feature_names)
    W_df.to_csv(f'W stats-lsm {method}.csv')

    selected_poly_indices = set()
    for PC in range(max_PC):
        # 找到W_matrix中大于零的元素的索引
        positive_indices = np.where(W_matrix[PC] > 0)[0]
        if len(positive_indices) == 0:
            positive_indices = np.argsort(W_matrix[PC])[-10:]
        selected_poly_indices.update(positive_indices)  # 更新被选中的polynomial terms的索引
    selected_poly_indices = list(selected_poly_indices)
    save_selected_poly_terms.save_selected_poly_terms(selected_poly_indices, method = method, current_time = current_time)

    indices = np.load(f'indices_of_train_poly_terms {method}.npy', allow_pickle=True)
    selected_poly_terms_train = np.load(f'selected_poly_terms_train {method}.npy', allow_pickle=True)
    selected_poly_terms_test = np.load(f'selected_poly_terms_test {method}.npy', allow_pickle=True)

    output_file = f'Outputs for regression {method}.txt'
    sys.stdout = open(output_file, 'w')
    # 打印时间戳
    print(f"Current timestamp: {current_time}")
    assessment(selected_poly_terms_train, train_labels, selected_poly_terms_test, test_labels, method)
    sys.stdout.close()

    # select by scores -----------------
    method = f"{kernel} score"
    filename = f"kPCA_{kernel}_eigenvalues.npy"
    eigenvalues = np.load(filename, allow_pickle=True)
    scores = np.zeros(len(poly_feature_names))
    for term in range(len(poly_feature_names)):
        score = 0
        for PC in range(max_PC):
            score += eigenvalues[PC] * W_matrix[PC, term]
        scores[term] = score
    np.save(f'{method}.npy', scores, allow_pickle=True)
    scores_df = pd.DataFrame(scores, index=poly_feature_names)
    scores_df.to_csv(f'{method}s.csv')
    positive_indices = np.where(scores > 0)[0]
    if len(positive_indices) == 0:
        positive_indices = np.argsort(W_matrix[PC])[-10:]
    save_selected_poly_terms.save_selected_poly_terms(positive_indices, method = method, current_time=current_time)

    indices = np.load(f'indices_of_train_poly_terms {method}.npy', allow_pickle=True)
    selected_poly_terms_train = np.load(f'selected_poly_terms_train {method}.npy', allow_pickle=True)
    selected_poly_terms_test = np.load(f'selected_poly_terms_test {method}.npy', allow_pickle=True)

    output_file = f'Outputs for regression {method}.txt'
    sys.stdout = open(output_file, 'w')
    # 打印时间戳
    print(f"Current timestamp: {current_time}")
    assessment(selected_poly_terms_train, train_labels, selected_poly_terms_test, test_labels, method)
    sys.stdout.close()
