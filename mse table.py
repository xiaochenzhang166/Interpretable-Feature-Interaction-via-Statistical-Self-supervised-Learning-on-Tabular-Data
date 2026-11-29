import pandas as pd

method_list = ['cosine top', 'cosine score',
               'rbf top', 'rbf score',
                'sigmoid top','sigmoid score',
               'original', 'cosine', 'rbf', 'sigmoid',
               'PCA', 'ICA', 'SVD',
               'lasso','SPORE-lasso',
               'RFE-poly','RFE-var']

# 将所有 DataFrame 放入一个列表
df_list = []
for method in method_list:
    filename = f'{method} mse.csv'
    df = pd.read_csv(filename)
    df_list.append(df)

# 使用 pd.concat() 合并 DataFrame
merged_df = pd.concat(df_list, ignore_index=True)
merged_df.set_index('method', inplace=True)
merged_df.to_csv('outputfile.csv', index=True)

# 将 DataFrame 转换为 LaTeX 表格
latex_table = merged_df.to_latex()
# 保存 LaTeX 表格到文件
with open('mse_table.tex', 'w') as file:
    file.write(latex_table)
