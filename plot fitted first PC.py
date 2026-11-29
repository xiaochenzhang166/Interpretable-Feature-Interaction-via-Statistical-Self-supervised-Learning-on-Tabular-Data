import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from kPCATools.sort_indices import top_n_indices

n_list = [1,2,20,50]
kernel_list = ['cosine','rbf','sigmoid','rff']
train_labels = np.load("labels_train.npy", allow_pickle=True)
poly_terms = np.load("poly_terms_train.npy", allow_pickle=True)


for kernel in kernel_list:
    train_kPC = np.load(f"training_KPC_matrix_{kernel}.npy", allow_pickle=True)
    W_matrix = np.load(f"W stats-lsm {kernel} top.npy", allow_pickle=True).T
    weighted_score = np.load(f"W stats-lsm {kernel} top.npy", allow_pickle=True)
    score_0 = W_matrix[:, 0]
    score_1 = W_matrix[:, 1]

    # # 随机抽取数据点
    # num_points_to_plot = 1000
    # random_sample_index = np.random.choice(np.arange(len(train_kPC)), size=num_points_to_plot, replace=False)
    # sampled_train_kPC_0 = train_kPC[random_sample_index, 0]
    # sampled_train_kPC_1 = train_kPC[random_sample_index, 1]
    # sampled_train_labels = train_labels[random_sample_index]

    plt.figure(figsize=(10, 6))
    plt.scatter(train_kPC[:, 0], train_labels)
    # 添加标签和标题
    plt.xlabel('Values for the First Component')
    plt.ylabel('Values for the Second Component')
    #plt.title('Scatter Plot of the First Two Kernel Principal Components (Higgs Dataset)')
    plt.legend(title='Class Labels')
    plt.grid(True)
    # 保存图片
    plot_filename = f'first PC-{kernel}.png'
    plt.savefig(plot_filename)
    plt.show()

    # first 2 terms by weighted scores
    # 对数组进行排序，返回索引
    sorted_indices = np.argsort(weighted_score)
    # 获取第1大和第2大值的索引
    index_of_max1 = sorted_indices[-1]
    index_of_max2 = sorted_indices[-2]
    poly1 = poly_terms[:,index_of_max1]
    poly2 = poly_terms[:, index_of_max2]

    plt.figure(figsize=(10, 6))
    plt.scatter(poly1, train_labels)
    # 添加标签和标题
    plt.xlabel('Values for the First Component')
    plt.ylabel('Values for the Second Component')
    #plt.title('Scatter Plot of the First Two Kernel Principal Components (Higgs Dataset)')
    plt.legend(title='Class Labels')
    plt.grid(True)
    # 保存图片
    plot_filename = f'first PC-{kernel}.png'
    plt.savefig(plot_filename)
    plt.show()


    # for n in n_list:
    #     indices_for_0 = top_n_indices(score_0, n)
    #     selected_poly_terms_for_0 = poly_terms[:,indices_for_0]
    #     linear_for_0 = LinearRegression()
    #     linear_for_0.fit(selected_poly_terms_for_0, train_kPC[:,0])
    #     fitted_PC_0 = linear_for_0.predict(selected_poly_terms_for_0)
    #
    #     indices_for_1 = top_n_indices(score_1, n)
    #     selected_poly_terms_for_1 = poly_terms[:,indices_for_1]
    #     linear_for_1 = LinearRegression()
    #     linear_for_1.fit(selected_poly_terms_for_1, train_kPC[:,1])
    #     fitted_PC_1 = linear_for_1.predict(selected_poly_terms_for_1)
    #
    #     sampled_fitted_PC_0 = fitted_PC_0[random_sample_index]
    #     sampled_fitted_PC_1 = fitted_PC_1[random_sample_index]
