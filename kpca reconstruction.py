import numpy as np
import pandas as pd
import pickle
from kPCATools.reconstructionError import reconstructionError

repeat_index = 1
kernel_list = ["cosine", "rbf", "sigmoid"]

train_variables = np.load("variables_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)

results = []
for kernel in kernel_list:
    filename = f'KPCA_decomposor_{kernel}.pkl'
    with open(filename, 'rb') as file:
        kpca = pickle.load(file)
    filename = f"training_KPC_matrix_{kernel}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    reconst_train_variables = kpca.inverse_transform(train_kPC)
    reconst_test_variables = kpca.inverse_transform(test_kPC)
    train_reconst_error = reconstructionError(train_variables, reconst_train_variables)
    test_reconst_error = reconstructionError(test_variables, reconst_test_variables)
    results.append({
        'kernel': kernel,
        'train_reconstruct_error': train_reconst_error,
        'test_reconstruct_error': test_reconst_error
    })

results_df = pd.DataFrame(results)
csv_filename = f"reconstruction error for kpca-{repeat_index}.csv"
results_df.to_csv(csv_filename, index=False)


