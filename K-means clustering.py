import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings('ignore')


states_data = pd.read_csv("../data_tut5/states_data.csv", index_col=0)
actions_data = pd.read_csv("../data_tut5/actions_data.csv", index_col=0)


X_state = states_data[['x', 'y', 'Angular_velocity']].values
X_action = actions_data[['Action']].values

scaler = StandardScaler()
init_method = 'k-means++'
n_clusters_list = [2, 4, 8, 16, 32]

X_state_scaled = scaler.fit_transform(X_state)
X_action_scaled = scaler.fit_transform(X_action)


def evaluate_space(X_data, space_name):
    results = []
    for n in n_clusters_list:
        kmeans = KMeans(n_clusters=n, init=init_method, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_data)

        inertia = kmeans.inertia_
        sil_score = silhouette_score(X_data, labels, sample_size=min(2000, len(X_data)),
                                     random_state=42) if n > 1 else 0

        results.append({
            'Clusters': n,
            'Inertia': round(inertia, 2),
            'Silhouette': round(sil_score, 4)
        })
    return pd.DataFrame(results)


df_state = evaluate_space(X_state_scaled, "State")
df_action = evaluate_space(X_action_scaled, "Action")

print("State Space ")
print(df_state.to_string(index=False))

print("\n Action Space")
print(df_action.to_string(index=False))

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(df_state['Clusters'], df_state['Inertia'], marker='o', color='b')
plt.title('Elbow Method: State Space')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.xticks(n_clusters_list)
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(df_action['Clusters'], df_action['Inertia'], marker='o', color='g')
plt.title('Elbow Method: Action Space')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.xticks(n_clusters_list)
plt.grid(True)

plt.tight_layout()
plt.savefig("exercise1_elbow.png", dpi=300)
plt.show()


best_n_state = 8
best_n_action = 4

kmeans_state_best = KMeans(n_clusters=best_n_state, init=init_method, random_state=42, n_init=10).fit(X_state_scaled)
kmeans_action_best = KMeans(n_clusters=best_n_action, init=init_method, random_state=42, n_init=10).fit(X_action_scaled)

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.scatter(X_state_scaled[:, 0], X_state_scaled[:, 1], c=kmeans_state_best.labels_, cmap='viridis', alpha=0.6, s=10)
plt.title(f'State Space Clustering (k={best_n_state})')
plt.xlabel('x (scaled)')
plt.ylabel('y (scaled)')
plt.colorbar(label='Cluster')

plt.subplot(1, 2, 2)
plt.scatter(X_action_scaled[:, 0], [0] * len(X_action_scaled), c=kmeans_action_best.labels_, cmap='viridis', alpha=0.6,
            s=10)
plt.title(f'Action Space Clustering (k={best_n_action})')
plt.xlabel('Action (scaled)')
plt.yticks([])
plt.colorbar(label='Cluster')

plt.tight_layout()
plt.savefig("exercise1_clusters.png", dpi=300)
plt.show()
