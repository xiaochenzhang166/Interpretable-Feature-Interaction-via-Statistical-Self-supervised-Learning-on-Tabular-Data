import numpy as np
import pandas as pd
from knockpy import KnockoffFilter
from kPCATools.rfflearn.cpu.rfflearn_cpu_pca import RFFPCA
from kPCATools import reconstructionError, regression_assessment
kernel = 'rff'

train_variables = np.load("variables_train.npy", allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)
poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)

rffPCA = RFFPCA()
train_kPC = rffPCA.fit_transform(train_variables)
test_kPC = rffPCA.transform(test_variables)
eigenvalues = rffPCA.pca.explained_variance_
regression_assessment.assessment(train_kPC, train_labels, test_kPC, test_labels, "rff")

filename = f"training_KPC_matrix_{kernel}.npy"
np.save(filename, train_kPC, allow_pickle=True)
filename = f"testing_KPC_matrix_{kernel}.npy"
np.save(filename, test_kPC, allow_pickle=True)
filename = f"kPCA_{kernel}_eigenvalues.npy"
np.save(filename, eigenvalues, allow_pickle=True)

# Select by W statistics ----------------------
method = f"{kernel} top"
W_matrix = [] # W matrix is a list.
max_PC = 50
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
np.save(f'W stats-lsm {method}.npy', W_matrix, allow_pickle=True)
W_df = pd.DataFrame(W_matrix.T, columns=range(1, max_PC+1), index=poly_feature_names)
W_df.to_csv(f'W stats-lsm {method}.csv')
