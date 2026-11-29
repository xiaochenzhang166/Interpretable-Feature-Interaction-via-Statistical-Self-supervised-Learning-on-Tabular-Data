import numpy as np

train_variables = np.load('variables_train.npy', allow_pickle=True)
# 保存 2D 数组为 CSV 文件
np.savetxt('variables_train.csv', train_variables, delimiter=',', fmt='%.6f')
