import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
import warnings
warnings.filterwarnings('ignore')

# 1. 读取数据
actions_data = pd.read_csv("../data_tut5/actions_data.csv", index_col=0)
X_action = actions_data[['Action']].values

# 2. 归一化
scaler = StandardScaler()
X_action_scaled = scaler.fit_transform(X_action)

# ==========================================
# 2.3: 画 Action Space 的 Dendrogram (average, threshold=1.0)
# ==========================================
# 取前 2000 个样本画图
X_action_sample = X_action_scaled[:2000]

# 使用你找到的最佳规则：average
Z = linkage(X_action_sample, method='average')

plt.figure(figsize=(12, 6))
dendrogram(Z, truncate_mode='lastp', p=30, leaf_rotation=90., leaf_font_size=10.)
plt.title('Hierarchical Clustering Dendrogram (Action Space, Average Linkage)')
plt.xlabel('Sample index or (cluster size)')
plt.ylabel('Distance')

# 🔥 画上你的最佳切割线：threshold = 1.0
best_threshold = 1.0
plt.axhline(y=best_threshold, color='r', linestyle='--', label=f'Best Threshold = {best_threshold} (4 Clusters)')
plt.legend()
plt.tight_layout()

# 保存到 exercise2 文件夹
plt.savefig("exercise2_dendrogram.png", dpi=300)
plt.show()