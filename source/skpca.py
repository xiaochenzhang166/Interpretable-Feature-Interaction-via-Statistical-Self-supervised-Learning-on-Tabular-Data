#PARAMETERS:
max_PC = 50

import numpy as np
from kPCATools.skpca import KernelPCA
import sys
from kPCATools import reconstructionError, regression_assessment
from datetime import datetime
# 获取当前时间
# current_time = datetime.now()
#
# output_file = "Baseline Outputs for regression.txt"
# sys.stdout = open(output_file, 'w')
# # 打印时间戳
# print(f"Current timestamp: {current_time}")

train_variables = np.load("variables_train.npy", allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

kpca = KernelPCA(kernel="cosine", n_components=max_PC, fit_inverse_transform=True)
train_kPC = kpca.fit_transform(train_variables)
test_kPC = kpca.transform(test_variables)


# kernels = ['cosine', 'rbf', 'sigmoid']
# for kernel in kernels:
#     filename = f"training_KPC_matrix_{kernel}.npy"
#     train_kPC = np.load(filename, allow_pickle=True)
#     filename = f"testing_KPC_matrix_{kernel}.npy"
#     test_kPC = np.load(filename, allow_pickle=True)
#     regression_assessment.assessment(train_kPC, train_labels, test_kPC, test_labels, kernel)

sys.stdout.close()
