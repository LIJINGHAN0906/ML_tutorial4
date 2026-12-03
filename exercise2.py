import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings

warnings.filterwarnings('ignore')

states_data = pd.read_csv("../data_tut5/states_data.csv", index_col=0)
actions_data = pd.read_csv("../data_tut5/actions_data.csv", index_col=0)
X_state = states_data[['x', 'y', 'Angular_velocity']].values
X_action = actions_data[['Action']].values

scaler = StandardScaler()
X_state_scaled = scaler.fit_transform(X_state)
X_action_scaled = scaler.fit_transform(X_action)

thresholds = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 15.0]
linkage_methods = ['ward', 'complete', 'average']


def evaluate_hierarchical(X_data):
    results = []
    for method in linkage_methods:
        for thresh in thresholds:

            model = AgglomerativeClustering(n_clusters=None, distance_threshold=thresh, linkage=method)
            labels = model.fit_predict(X_data)

            n_found = len(set(labels))

            if n_found > 1:
                sil_score = silhouette_score(X_data, labels)
                results.append({
                    'Linkage': method,
                    'Threshold': thresh,
                    'Clusters_Found': n_found,
                    'Silhouette': round(sil_score, 4)
                })
    return pd.DataFrame(results)


print("State Space ")
df_state = evaluate_hierarchical(X_state_scaled)

print(df_state.sort_values(by='Silhouette', ascending=False).head(5).to_string(index=False))

print("\n Action Space ")
df_action = evaluate_hierarchical(X_action_scaled)
print(df_action.sort_values(by='Silhouette', ascending=False).head(5).to_string(index=False))

