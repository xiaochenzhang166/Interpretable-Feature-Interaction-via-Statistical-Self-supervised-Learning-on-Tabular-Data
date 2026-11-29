import numpy as np

def calculate_T(W, step):
    W = np.array(W)
    t = 0
    min_ratio = float('inf')  # 初始化为无穷大，以便找到更小的比值

    while True:
        t += step
        numerator = 1 + np.sum(W <= -t)
        denominator = np.sum(W >= t)

        # 如果分母为0，则跳出循环以避免除以零的错误
        if denominator == 0:
            print("Denominator is zero, breaking out of loop.")
            return T, min_ratio

        ratio = numerator / denominator
        print("denominator:", denominator)
        print("ratio:", ratio)

        # 更新最小ratio值
        if ratio < min_ratio:
            min_ratio = ratio

    return min_ratio

# 禁用NumPy的科学计数法
np.set_printoptions(suppress=True)

# cosine
W = np.load("W stats-lsm cosine top.npy")
alpha = 0.2
step = 0.00001
T, min_ratio = calculate_T(W, alpha, step)
print(f"The min ratio for cosine kernel iFeSyn is: {min_ratio:.7f}")

# # rbf
# W = np.load("W stats-lsm rbf top.npy")
# alpha = 0.2
# step = 0.00001
# T, min_ratio = calculate_T(W, alpha, step)
# print(f"The min ratio for cosine kernel iFeSyn is: {min_ratio:.7f}")
