import numpy as np
from sklearn.decomposition import FastICA,TruncatedSVD,SparsePCA
import sys
from kPCATools import reconstructionError, classification_assessment
from datetime import datetime
# 获取当前时间
current_time = datetime.now()

output_file = "Baseline Outputs for regression.txt"
sys.stdout = open(output_file, 'w')
# 打印时间戳
print(f"Current timestamp: {current_time}")

train_variables = np.load("variables_train.npy", allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)
classification_assessment.assessment(train_variables, train_labels, test_variables, test_labels, "original")

spca = SparsePCA()
train_PC = spca.fit_transform(train_variables)
test_PC = spca.transform(test_variables)
np.save("training_PC_matrix.npy", train_PC, allow_pickle=True)
np.save("testing_PC_matrix.npy", test_PC, allow_pickle=True)
reconstructed_train_variables = spca.inverse_transform(train_PC)
reconstructionError.reconstructionError(reconstructed_train_variables, train_variables)
classification_assessment.assessment(train_PC, train_labels, test_PC, test_labels, "PCA")

kernels = ['cosine', 'rbf', 'sigmoid']
for kernel in kernels:
    filename = f"training_KPC_matrix_{kernel}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    classification_assessment.assessment(train_kPC, train_labels, test_kPC, test_labels, kernel)

ica = FastICA()
train_ICA = ica.fit_transform(train_variables)
test_ICA = ica.transform(test_variables)
np.save("training_ICA_matrix.npy", train_ICA, allow_pickle=True)
np.save("testing_ICA_matrix.npy", test_ICA, allow_pickle=True)
classification_assessment.assessment(train_ICA, train_labels, test_ICA, test_labels, "ICA")
reconstructed_train_variables = ica.inverse_transform(train_ICA)
reconstructionError.reconstructionError(reconstructed_train_variables, train_variables)

svd = TruncatedSVD()
train_SVD = svd.fit_transform(train_variables)
test_SVD = svd.transform(test_variables)
np.save("training_SVD_matrix.npy", train_SVD, allow_pickle=True)
np.save("testing_SVD_matrix.npy", test_SVD, allow_pickle=True)
classification_assessment.assessment(train_SVD, train_labels, test_SVD, test_labels, "SVD")
reconstructed_train_variables = svd.inverse_transform(train_SVD)
reconstructionError.reconstructionError(reconstructed_train_variables, train_variables)

sys.stdout.close()
