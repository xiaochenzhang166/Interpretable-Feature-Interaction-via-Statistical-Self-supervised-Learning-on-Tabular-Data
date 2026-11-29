import numpy as np
from sklearn.decomposition import PCA
import sys
from kPCATools import reconstructionError, regression_assessment

# 显著的主成分个数
significant_PC_num = 6

significant_index_list = list(range(significant_PC_num))
train_PC = np.load("training_PC_matrix.npy", allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_PC = np.load("testing_PC_matrix.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

significant_train_PC = train_PC[:,significant_index_list]
significant_test_PC = test_PC[:, significant_index_list]
regression_assessment.assessment(significant_train_PC, train_labels, significant_test_PC, test_labels, "thresholding_PCA")
