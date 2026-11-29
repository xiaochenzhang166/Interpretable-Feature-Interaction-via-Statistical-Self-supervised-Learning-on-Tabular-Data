import numpy as np
from sklearn.decomposition import FastICA,TruncatedSVD,SparsePCA
import sys
from kPCATools import reconstructionError, regression_assessment
from datetime import datetime
repeat_index = 1

train_variables = np.load("variables_train.npy", allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

kernels = ['cosine', 'rbf', 'sigmoid']
for kernel in kernels:
    spca = SparsePCA()
    filename = f"training_KPC_matrix_{kernel}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    train_SKPC = spca.fit_transform(train_kPC)
    test_SKPC = spca.transform(test_kPC)
    regression_assessment.assessment(train_SKPC, train_labels, test_SKPC, test_labels, f"SKPCA-{kernel}-{repeat_index}")
