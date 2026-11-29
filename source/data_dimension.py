import numpy as np

variables = np.load("Original Dataset_variables.npy", allow_pickle=True)
polyterms = np.load('poly_terms_train.npy', allow_pickle=True)

print(variables.shape)
print(polyterms.shape)
