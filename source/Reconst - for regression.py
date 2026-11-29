# PARAMETERS
numbers_of_terms = [1,2,5,10,20]
kernel_name_list = ["cosine","rbf","sigmoid"]
repeat_index = 1

import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from kPCATools import reconstructionError
from datetime import datetime
import sys

# 获取当前时间
current_time = datetime.now()

poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_variables = np.load("variables_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
train_labels = np.load('labels_train.npy', allow_pickle=True)

output_file = f"Reconstruction error by all top W statistics.txt"
sys.stdout = open(output_file, 'w')

for kernel_name in kernel_name_list:
    results = []
    print("---------------",kernel_name,"---------------")
    file_name = f"KPCA_decomposor_{kernel_name}.pkl"
    with open(file_name, 'rb') as f:
        kpca = pickle.load(f)
    filename = f"training_KPC_matrix_{kernel_name}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel_name}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    W_matrix = np.load(f'W stats-lsm {kernel_name} top.npy', allow_pickle=True)
    max_PC = W_matrix.shape[0]

    for top_terms in numbers_of_terms:
        predicted_train_kPC_matrix = []
        predicted_test_kPC_matrix = []
        for PC in range(max_PC):
            top_indices = np.argsort(W_matrix[PC])[-top_terms:]  # 找到W值最大的前top_terms个indices
            selected_poly_terms_train = poly_terms_train[:,top_indices]
            selected_poly_terms_test = poly_terms_test[:,top_indices]
            linear = LinearRegression()
            linear.fit(selected_poly_terms_train, train_kPC[:,PC])
            predicted_train_kPC = linear.predict(selected_poly_terms_train)
            predicted_train_kPC_matrix.append(predicted_train_kPC)
            predicted_test_kPC = linear.predict(selected_poly_terms_test)
            predicted_test_kPC_matrix.append(predicted_test_kPC)

            if top_terms == 1 and PC in {0, 1}:
                # 绘制散点图
                plt.figure(figsize=(10, 6))
                plt.scatter(train_kPC[:,PC], train_labels, c='blue', label=f'True kPC {PC+1} vs True Labels')
                plt.xlabel(f'Train kPC {PC+1}')
                plt.ylabel('True Train Labels')
                plt.title(f'Scatter Plot for True kPC {PC+1}')
                plt.legend()
                plt.grid(True)

                # 保存图片
                plot_filename = f'scatter_plot_for_Ture_kPC_{PC+1}.png'
                plt.savefig(plot_filename)
                plt.close()

            if PC in {0, 1}:
                # 绘制散点图
                plt.figure(figsize=(10, 6))
                plt.scatter(predicted_train_kPC, train_labels, c='blue', label=f'PC {PC+1} Predicted vs True Labels')
                plt.xlabel(f'Predicted Train kPC {PC+1}')
                plt.ylabel('True Train Labels')
                plt.title(f'Scatter Plot for Predicted kPC {PC+1}')
                plt.legend()
                plt.grid(True)

                # 保存图片
                plot_filename = f'scatter_plot_for_predicted_kPC_{PC+1}_with_top_{top_terms}_W-{kernel_name}.png'
                plt.savefig(plot_filename)
                plt.close()

        predicted_train_kPC_matrix = np.vstack(predicted_train_kPC_matrix).T
        predicted_test_kPC_matrix = np.vstack(predicted_test_kPC_matrix).T

        print(f"Number of top terms is {top_terms}")
        print("train reconst. error:")
        reconst_train_variables = kpca.inverse_transform(predicted_train_kPC_matrix)
        train_reconstruct_Error = reconstructionError.reconstructionError(train_variables, reconst_train_variables)
        print("test reconst. error:")
        reconst_test_variables = kpca.inverse_transform(predicted_test_kPC_matrix)
        test_reconstruct_Error = reconstructionError.reconstructionError(test_variables, reconst_test_variables)
        print("--------")

        results.append({
            'top_terms': top_terms,
            'train_reconstruct_error': train_reconstruct_Error,
            'test_reconstruct_error': test_reconstruct_Error
        })

    # 转换为DataFrame
    results_df = pd.DataFrame(results)

    # 保存为CSV文件
    csv_filename = f"Reconstruction_error_by_top_W_{kernel_name}-{repeat_index}.csv"
    results_df.to_csv(csv_filename, index=False)


sys.stdout.close()


# -----------------------------------------
# PARAMETERS
numbers_of_terms = [1,2,5,10,20]
kernel_name_list = ["cosine","rbf","sigmoid"]

import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from kPCATools import reconstructionError
from datetime import datetime
import sys

# 获取当前时间
current_time = datetime.now()

poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_variables = np.load("variables_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
train_labels = np.load('labels_train.npy', allow_pickle=True)

output_file = f"Reconstruction error by k-th W statistics.txt"
sys.stdout = open(output_file, 'w')

for kernel_name in kernel_name_list:
    results = []
    print("---------------",kernel_name,"---------------")
    file_name = f"KPCA_decomposor_{kernel_name}.pkl"
    with open(file_name, 'rb') as f:
        kpca = pickle.load(f)
    filename = f"training_KPC_matrix_{kernel_name}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel_name}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    W_matrix = np.load(f'W stats-lsm {kernel_name} top.npy', allow_pickle=True)
    max_PC = W_matrix.shape[0]

    for top_terms in numbers_of_terms:
        predicted_train_kPC_matrix = []
        predicted_test_kPC_matrix = []
        for PC in range(max_PC):
            top_indices = [np.argsort(W_matrix[PC])[-top_terms]]  # 找到W值最大的%第%top_terms个term
            selected_poly_terms_train = poly_terms_train[:,top_indices]
            selected_poly_terms_test = poly_terms_test[:,top_indices]
            linear = LinearRegression()
            linear.fit(selected_poly_terms_train, train_kPC[:,PC])
            predicted_train_kPC = linear.predict(selected_poly_terms_train)
            predicted_train_kPC_matrix.append(predicted_train_kPC)
            predicted_test_kPC = linear.predict(selected_poly_terms_test)
            predicted_test_kPC_matrix.append(predicted_test_kPC)

            if PC in {0, 1}:
                # 绘制散点图
                plt.figure(figsize=(10, 6))
                plt.scatter(predicted_train_kPC, train_labels, c='blue', label=f'PC {PC+1} Predicted vs True Labels')
                plt.xlabel(f'Predicted Train kPC {PC+1}')
                plt.ylabel('True Train Labels')
                plt.title(f'Scatter Plot for Predicted kPC {PC+1}')
                plt.legend()
                plt.grid(True)

                # 保存图片
                plot_filename = f'scatter_plot_for_predicted_kPC_{PC+1}_with_{top_terms}-th_W-{kernel_name}.png'
                plt.savefig(plot_filename)
                plt.close()

        predicted_train_kPC_matrix = np.vstack(predicted_train_kPC_matrix).T
        predicted_test_kPC_matrix = np.vstack(predicted_test_kPC_matrix).T

        print(f"Number of top terms is {top_terms}")
        print("train reconst. error:")
        reconst_train_variables = kpca.inverse_transform(predicted_train_kPC_matrix)
        train_reconstruct_Error = reconstructionError.reconstructionError(train_variables, reconst_train_variables)
        print("test reconst. error:")
        reconst_test_variables = kpca.inverse_transform(predicted_test_kPC_matrix)
        test_reconstruct_Error = reconstructionError.reconstructionError(test_variables, reconst_test_variables)
        print("--------")

        results.append({
            'top_terms': top_terms,
            'train_reconstruct_error': train_reconstruct_Error,
            'test_reconstruct_error': test_reconstruct_Error
        })

    # 转换为DataFrame
    results_df = pd.DataFrame(results)

    # 保存为CSV文件
    csv_filename = f"Reconstruction_error_by_k-th_W_{kernel_name}-{repeat_index}.csv"
    results_df.to_csv(csv_filename, index=False)


sys.stdout.close()

# ------------------------------------
# PARAMETERS
numbers_of_terms = [1,2,5,10,20]
kernel_name_list = ["cosine","rbf","sigmoid"]

import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from kPCATools import reconstructionError
from datetime import datetime
import sys

# 获取当前时间
current_time = datetime.now()

poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_variables = np.load("variables_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
train_labels = np.load('labels_train.npy', allow_pickle=True)

output_file = f"Reconstruction error by all top scores.txt"
sys.stdout = open(output_file, 'w')

for kernel_name in kernel_name_list:
    results = []
    print("---------------",kernel_name,"---------------")
    file_name = f"KPCA_decomposor_{kernel_name}.pkl"
    with open(file_name, 'rb') as f:
        kpca = pickle.load(f)
    filename = f"training_KPC_matrix_{kernel_name}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel_name}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    W_matrix = np.load(f'W stats-lsm {kernel_name} top.npy', allow_pickle=True)
    max_PC = W_matrix.shape[0]
    scores = np.load(f'{kernel_name} score.npy', allow_pickle=True)

    for top_terms in numbers_of_terms:
        predicted_train_kPC_matrix = []
        predicted_test_kPC_matrix = []
        top_indices = np.argsort(scores)[-top_terms:]  # 找到W值最大的前top_terms个indices
        for PC in range(max_PC):
            selected_poly_terms_train = poly_terms_train[:,top_indices]
            selected_poly_terms_test = poly_terms_test[:,top_indices]
            linear = LinearRegression()
            linear.fit(selected_poly_terms_train, train_kPC[:,PC])
            predicted_train_kPC = linear.predict(selected_poly_terms_train)
            predicted_train_kPC_matrix.append(predicted_train_kPC)
            predicted_test_kPC = linear.predict(selected_poly_terms_test)
            predicted_test_kPC_matrix.append(predicted_test_kPC)

            if PC in {0, 1}:
                # 绘制散点图
                plt.figure(figsize=(10, 6))
                plt.scatter(predicted_train_kPC, train_labels, c='blue', label=f'PC {PC+1} Predicted vs True Labels')
                plt.xlabel(f'Predicted Train kPC {PC+1}')
                plt.ylabel('True Train Labels')
                plt.title(f'Scatter Plot for Predicted kPC {PC+1}')
                plt.legend()
                plt.grid(True)

                # 保存图片
                plot_filename = f'scatter_plot_for_predicted_kPC_{PC+1}_with_top_{top_terms}_scores-{kernel_name}.png'
                plt.savefig(plot_filename)
                plt.close()

        predicted_train_kPC_matrix = np.vstack(predicted_train_kPC_matrix).T
        predicted_test_kPC_matrix = np.vstack(predicted_test_kPC_matrix).T

        print(f"Number of top terms is {top_terms}")
        print("train reconst. error:")
        reconst_train_variables = kpca.inverse_transform(predicted_train_kPC_matrix)
        train_reconstruct_Error = reconstructionError.reconstructionError(train_variables, reconst_train_variables)
        print("test reconst. error:")
        reconst_test_variables = kpca.inverse_transform(predicted_test_kPC_matrix)
        test_reconstruct_Error = reconstructionError.reconstructionError(test_variables, reconst_test_variables)
        print("--------")

        results.append({
            'top_terms': top_terms,
            'train_reconstruct_error': train_reconstruct_Error,
            'test_reconstruct_error': test_reconstruct_Error
        })

    # 转换为DataFrame
    results_df = pd.DataFrame(results)

    # 保存为CSV文件
    csv_filename = f"Reconstruction_error_by_top_scores_{kernel_name}-{repeat_index}.csv"
    results_df.to_csv(csv_filename, index=False)


sys.stdout.close()

# --------------------------------
# PARAMETERS
numbers_of_terms = [1,2,5,10,20]
kernel_name_list = ["cosine","rbf","sigmoid"]

import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from kPCATools import reconstructionError
from datetime import datetime
import sys

# 获取当前时间
current_time = datetime.now()

poly_terms_train = np.load('poly_terms_train.npy',allow_pickle=True)
poly_terms_test = np.load('poly_terms_test.npy',allow_pickle=True)
poly_feature_names = np.load('poly_feature_names.npy', allow_pickle=True)
train_variables = np.load("variables_train.npy", allow_pickle=True)
test_variables = np.load("variables_test.npy", allow_pickle=True)
train_labels = np.load('labels_train.npy', allow_pickle=True)

output_file = f"Reconstruction error by k-th scores.txt"
sys.stdout = open(output_file, 'w')

for kernel_name in kernel_name_list:
    results = []
    print("---------------",kernel_name,"---------------")
    file_name = f"KPCA_decomposor_{kernel_name}.pkl"
    with open(file_name, 'rb') as f:
        kpca = pickle.load(f)
    filename = f"training_KPC_matrix_{kernel_name}.npy"
    train_kPC = np.load(filename, allow_pickle=True)
    filename = f"testing_KPC_matrix_{kernel_name}.npy"
    test_kPC = np.load(filename, allow_pickle=True)
    W_matrix = np.load(f'W stats-lsm {kernel_name} top.npy', allow_pickle=True)
    max_PC = W_matrix.shape[0]
    scores = np.load(f'{kernel_name} score.npy', allow_pickle=True)

    for top_terms in numbers_of_terms:
        predicted_train_kPC_matrix = []
        predicted_test_kPC_matrix = []
        top_indices = [np.argsort(scores)[-top_terms]]  # 找到W值最大的%第%top_terms个term
        for PC in range(max_PC):
            selected_poly_terms_train = poly_terms_train[:,top_indices]
            selected_poly_terms_test = poly_terms_test[:,top_indices]
            linear = LinearRegression()
            linear.fit(selected_poly_terms_train, train_kPC[:,PC])
            predicted_train_kPC = linear.predict(selected_poly_terms_train)
            predicted_train_kPC_matrix.append(predicted_train_kPC)
            predicted_test_kPC = linear.predict(selected_poly_terms_test)
            predicted_test_kPC_matrix.append(predicted_test_kPC)

            if PC in {0, 1}:
                # 绘制散点图
                plt.figure(figsize=(10, 6))
                plt.scatter(predicted_train_kPC, train_labels, c='blue', label=f'PC {PC+1} Predicted vs True Labels')
                plt.xlabel(f'Predicted Train kPC {PC+1}')
                plt.ylabel('True Train Labels')
                plt.title(f'Scatter Plot for Predicted kPC {PC+1}')
                plt.legend()
                plt.grid(True)

                # 保存图片
                plot_filename = f'scatter_plot_for_predicted_kPC_{PC+1}_with_{top_terms}-th_score-{kernel_name}.png'
                plt.savefig(plot_filename)
                plt.close()

        predicted_train_kPC_matrix = np.vstack(predicted_train_kPC_matrix).T
        predicted_test_kPC_matrix = np.vstack(predicted_test_kPC_matrix).T

        print(f"Number of top terms is {top_terms}")
        print("train reconst. error:")
        reconst_train_variables = kpca.inverse_transform(predicted_train_kPC_matrix)
        train_reconstruct_Error = reconstructionError.reconstructionError(train_variables, reconst_train_variables)
        print("test reconst. error:")
        reconst_test_variables = kpca.inverse_transform(predicted_test_kPC_matrix)
        test_reconstruct_Error = reconstructionError.reconstructionError(test_variables, reconst_test_variables)
        print("--------")

        results.append({
            'top_terms': top_terms,
            'train_reconstruct_error': train_reconstruct_Error,
            'test_reconstruct_error': test_reconstruct_Error
        })

    # 转换为DataFrame
    results_df = pd.DataFrame(results)

    # 保存为CSV文件
    csv_filename = f"Reconstruction_error_by_k-th_score_{kernel_name}-{repeat_index}.csv"
    results_df.to_csv(csv_filename, index=False)


sys.stdout.close()
