import numpy as np
from sklearn.decomposition import SparsePCA
import sys
from datetime import datetime
from kPCATools import reconstructionError, regression_assessment
# 获取当前时间
current_time = datetime.now()

output_file = "poly PCA.txt"
sys.stdout = open(output_file, 'w')
# 打印时间戳
print(f"Current timestamp: {current_time}")

# === 数据加载 ===
poly_terms_train = np.load('poly_terms_train.npy', allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy', allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_labels = np.load("labels_train.npy", allow_pickle=True)
test_labels = np.load("labels_test.npy", allow_pickle=True)

spca = SparsePCA()
train_PC = spca.fit_transform(poly_terms_train)
test_PC = spca.transform(poly_terms_test)
reconstructed_train_variables = spca.inverse_transform(train_PC)
reconstructionError.reconstructionError(reconstructed_train_variables, poly_terms_train)
regression_assessment.assessment(train_PC, train_labels, test_PC, test_labels, "poly PCA")

sys.stdout.close()
