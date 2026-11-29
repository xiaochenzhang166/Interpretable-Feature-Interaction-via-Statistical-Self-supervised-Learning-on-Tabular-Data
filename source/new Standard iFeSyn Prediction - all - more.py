#PARAMETERS:
kernel_list = ["cosine", "rbf", "sigmoid"]
max_PC_list = [1, 2, 3, 50]
k_list = [75, 100, 125, 150]
sortings = ['weighted', 'average']
repeat_index = 1

import numpy as np
import pandas as pd
from kPCATools.NEW_regression_assessment import assessment

poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
train_labels = np.load('labels_train.npy', allow_pickle=True)
test_labels = np.load('labels_test.npy', allow_pickle=True)

for kernel in kernel_list:
    prediction_results = []
    for max_PC in max_PC_list:
        for k in k_list:
            for sorting_way in sortings:
                indices_file_name = f"{kernel}-{max_PC}-{k}-{sorting_way}-indices.npy"
                indices = np.load(indices_file_name, allow_pickle=True)
                selected_poly_terms_train = poly_terms_train[:,indices]
                selected_poly_terms_test = poly_terms_test[:,indices]
                result = assessment(selected_poly_terms_train, train_labels, selected_poly_terms_test, test_labels, kernel, max_PC, k, sorting_way)
                prediction_results.append(result)
                print(f"{kernel}-{max_PC}-{k}-{sorting_way} dataframe finished")

    prediction_results_df = pd.DataFrame(prediction_results)
    csv_filename = f"Prediction for iFeSyn-{kernel}-{repeat_index}-more.csv"
    prediction_results_df.to_csv(csv_filename, index=False)
