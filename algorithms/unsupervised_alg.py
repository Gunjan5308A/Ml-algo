
#============================================== KMeans Clustering ==============================================

def train_kmeans(X, n_clusters=3):
    code = f"""
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

class KMeansClustering:
    def __init__(self, n_clusters={n_clusters}, random_state=0):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )

    def fit(self, X):
        X_scaled = self.scaler.fit_transform(X)
        self.labels = self.model.fit_predict(X_scaled)
        return self

    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)


model = KMeansClustering()
model.fit({X})
labels = model.labels
"""
    return code


#============================================== DBSCAN Clustering ==============================================

def train_dbscan(X, eps=0.5, min_samples=5):
    code = f"""
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

class DBSCANClustering:
    def __init__(self, eps={eps}, min_samples={min_samples}):
        self.eps = eps
        self.min_samples = min_samples
        self.scaler = StandardScaler()
        self.model = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples
        )

    def fit(self, X):
        X_scaled = self.scaler.fit_transform(X)
        self.labels = self.model.fit_predict(X_scaled)
        return self


model = DBSCANClustering()
model.fit({X})
labels = model.labels
"""
    return code
