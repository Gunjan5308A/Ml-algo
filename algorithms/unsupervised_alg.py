from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler


def train_kmeans(X, n_clusters):
    """
    Train a KMeans clustering model.

    Args:
        X (array-like): Input data features.
        n_clusters (int): The number of clusters to form.

    Returns:
        KMeans: An instance of the trained KMeans model.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=0)
    kmeans.fit(X_scaled)

    return kmeans

def train_dbscan(X, eps=0.5, min_samples=5):
    """
    Train a DBSCAN clustering model.

    Args:
        X (array-like): Input data features.
        eps (float): The maximum distance between two samples for them to be considered as in the same neighborhood.
        min_samples (int): The number of samples in a neighborhood for a point to be considered as a core point.

    Returns:
        DBSCAN: An instance of the trained DBSCAN model.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    dbscan.fit(X_scaled)

    return dbscan

