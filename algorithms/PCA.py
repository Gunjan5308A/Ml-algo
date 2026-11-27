
def apply_pca(X, components):
    code = f"""
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform({X})

pca = PCA(n_components={components})
X_pca = pca.fit_transform(X_scaled)

print(pca.explained_variance_ratio_)
"""
    return code





