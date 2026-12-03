import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

states_data = pd.read_csv("../data_tut5/states_data.csv", index_col=0)
X_state = states_data[['x', 'y', 'Angular_velocity']].values

scaler = StandardScaler()
X_state_scaled = scaler.fit_transform(X_state)

pca_3d = PCA(n_components=3)
pca_3d.fit(X_state_scaled)

explained_variance = pca_3d.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

print(" Explained Variance")
for i, (var, cum_var) in enumerate(zip(explained_variance, cumulative_variance)):
    print(f"PC{i+1}: {var*100:.2f}% (Cumulative: {cum_var*100:.2f}%)")

plt.figure(figsize=(8, 5))
plt.bar(['PC1', 'PC2', 'PC3'], explained_variance * 100, color=['blue', 'orange', 'green'], alpha=0.7)
plt.title('Explained Variance Ratio by Principal Component')
plt.ylabel('Variance Explained (%)')
plt.xlabel('Principal Component')

for i, v in enumerate(explained_variance * 100):
    plt.text(i, v + 1, f"{v:.1f}%", ha='center')
plt.tight_layout()
plt.savefig("exercise3_variance.png", dpi=300)
plt.show()

pca_2d = PCA(n_components=2)
X_state_2d = pca_2d.fit_transform(X_state_scaled)
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
plt.scatter(X_state_2d[:, 0], X_state_2d[:, 1], alpha=0.6, s=10, c='purple')
plt.title('2D Projection using PCA (2 Components)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.scatter(X_state_scaled[:, 0], X_state_scaled[:, 1], alpha=0.6, s=10, c='teal')
plt.title('Original 3D Data (x-y Plane Projection)')
plt.xlabel('x (Scaled)')
plt.ylabel('y (Scaled)')
plt.grid(True)

plt.tight_layout()
plt.savefig("exercise3_2_compare.png", dpi=300)
plt.show()
plt.close()