from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def apply_pca(X, components):
    # 1. Scale data (recommended)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 2. Apply PCA
    pca = PCA(n_components=components)
    X_pca = pca.fit_transform(X_scaled)

    # 3. Check explained variance
    print(pca.explained_variance_ratio_)

    return X_pca


