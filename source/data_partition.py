# PARAMETERS:
seed = 1
train_sample_size = 5000
test_sample_size = 2000
# Input files: Original Dataset_variables.npy, Original Dataset_labels.npy
# Output files: variables_train.npy, labels_train.npy, variables_test.npy, labels_test.npy

import numpy as np
from sklearn.preprocessing import PolynomialFeatures

variables = np.load("Original Dataset_variables.npy", allow_pickle=True)
labels = np.load("Original Dataset_labels.npy", allow_pickle=True)

# 随机选择train data
np.random.seed(seed)
train_indices = np.random.choice(variables.shape[0], train_sample_size, replace=False)
# 随机选择test data
test_indices = np.random.choice(variables.shape[0], test_sample_size, replace=False)

# 使用随机选择的索引提取行数据
train_variables = variables[train_indices]
train_labels = labels[train_indices]
test_variables = variables[test_indices]
test_labels = labels[test_indices]

np.save('variables_train.npy', train_variables, allow_pickle=True)
np.save('labels_train.npy', train_labels, allow_pickle=True)
np.save('variables_test.npy', test_variables, allow_pickle=True)
np.save('labels_test.npy', test_labels, allow_pickle=True)

poly = PolynomialFeatures(2, include_bias=True)
poly_terms_train = poly.fit_transform(train_variables)
poly_terms_test = poly.transform(test_variables)
poly_feature_names = poly.get_feature_names_out()

np.save('poly_terms_train.npy', poly_terms_train, allow_pickle=True)
np.save('poly_terms_test.npy', poly_terms_test, allow_pickle=True)
np.save("poly_feature_names.npy", poly_feature_names, allow_pickle=True)
