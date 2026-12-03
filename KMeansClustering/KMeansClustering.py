import numpy as np

class KMeans:
    def __init__(self, n_clusters = 3, max_iter = 100):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.centroids = None
        self.labels = None
        self.inertia = None

    def _assign(self, X):
        # Squared Euclidean distance from each point to each centroid, pick nearest
        dists = np.sum((X[:, None, :] - self.centroids[None, :, :]) ** 2, axis = 2)
        return np.argmin(dists, axis = 1)

    def fit(self, X):
        # Seed n_clusters centroids from random distinct points
        idx = np.random.choice(len(X), self.n_clusters, replace = False)
        self.centroids = X[idx].astype(float)

        for _ in range(self.max_iter):
            labels = self._assign(X)
            # Recompute centroids as cluster means (keep old centroid if cluster is empty)
            new_centroids = np.array([
                X[labels == c].mean(axis = 0) if np.any(labels == c) else self.centroids[c] for c in range(self.n_clusters)
            ])
            if np.allclose(new_centroids, self.centroids):
                self.centroids = new_centroids
                break
            self.centroids = new_centroids

        self.labels = self._assign(X)
        # Inertia = sum of squared distances of points to their assigned centroid
        self.inertia = np.sum((X - self.centroids[self.labels]) ** 2)
        return self

    def predict(self, X):
        return self._assign(X)

# Example usage
if __name__ == '__main__':
    np.random.seed(0)

    # Generate 3 Gaussian blobs
    true_centers = np.array([[0.0, 0.0], [5.0, 5.0], [0.0, 6.0]])
    X = np.vstack([c + np.random.randn(50, 2) for c in true_centers])

    # Clusters
    model = KMeans(n_clusters = 3).fit(X)
    
    print("Final centroids:")
    print(np.round(model.centroids, 3))
    print("Inertia:", round(model.inertia, 3))

    # Correctness signal: each recovered centroid should be near a true center
    matched = [np.min(np.sum((c - true_centers) ** 2, axis = 1)) ** 0.5 for c in model.centroids]

    print("Max distance from a true center:", round(max(matched), 3))