import heapq
import warnings
import numpy as np
from scipy.spatial.distance import cdist
from skimage.color import rgb2lab
from skimage.measure import label
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

#define the clustering methods and the number of samples to fit for each method 
METHODS = ["KMeans", "GMM", "Agglomerative"]
FIT_SAMPLES = {"KMeans": 10000, "GMM": 10000, "Agglomerative": 3000}


def get_features(img, lambda_weight=None):
   #use the rgb2lab to convert the image to lab colorspace and normalize the color
    h, w, _ = img.shape
    lab = rgb2lab(img)
    color = (lab / 100.0).reshape(-1, 3)
    if lambda_weight is None:  
        return color.astype(np.float32), lab #return the color feature
    y, x = np.indices((h, w))
    pos = np.stack([x.ravel(), y.ravel()], axis=1) / (max(h, w) - 1) #normalize the position feature
    return np.hstack([color, lambda_weight * pos]).astype(np.float32), lab


def run_clustering(features, method_name, k, seed=42): #function to run the algorithms 
    n = min(FIT_SAMPLES[method_name], len(features))
    rng = np.random.default_rng(seed) #take a random sample of the feautures to fit the clustering model
    sample = features[rng.choice(len(features), n, replace=False)]

    if method_name == "KMeans":
        model = KMeans(n_clusters=k, random_state=seed, n_init=4, max_iter=100)
        return model.fit(sample).predict(features)
    
    if method_name == "GMM": 
        model = GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-5, n_init=2, max_iter=100, random_state=seed) #every cluster can have a elliptical shape and the covariance matrix is regularized to avoid singularities
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning) #to ignore the convergence warning that may occur during the fitting of the GMM model
            return model.fit(sample).predict(features)
        
    if method_name == "Agglomerative": 
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(sample)
        centroids = np.stack([sample[labels == c].mean(0) for c in range(k)])
        return np.concatenate([cdist(features[i:i + 20000], centroids).argmin(1) #calculate the distance between the features and the centroids and assign the label of the closest centroid to each feature
                               for i in range(0, len(features), 20000)])
    raise ValueError(f"Method {method_name} not recognized")


def to_k_regions(cluster_map, lab_img, k): #from a cluster map, convert it to k connected regions
    comp = label(cluster_map, connectivity=1, background=-1) - 1 #divide the cluster map into connected components using 4-connectivity and label them
    n = comp.max() + 1
    size = np.bincount(comp.ravel(), minlength=n).astype(float)
    total = np.stack([np.bincount(comp.ravel(), lab_img[..., c].ravel(), n)
                      for c in range(3)], axis=1)
    a = np.concatenate([comp[:, :-1].ravel(), comp[:-1].ravel()])
    b = np.concatenate([comp[:, 1:].ravel(), comp[1:].ravel()])
    pairs = np.unique(np.sort(np.stack([a, b], 1)[a != b], axis=1), axis=0)
    neigh = [set() for _ in range(n)]
    for i, j in pairs.tolist():
        neigh[i].add(j)
        neigh[j].add(i)

    parent = np.arange(n)
    heap = [(size[i], i) for i in range(n)]
    heapq.heapify(heap)
    alive = n
    while alive > k:
        s, i = heapq.heappop(heap) #take the smallest component from the heap
        if parent[i] != i or s != size[i]:
            continue 
        cand = np.fromiter(neigh[i], int)
        dist = ((total[cand] / size[cand, None] - total[i] / size[i]) ** 2).sum(1)
        
        j = int(cand[dist.argmin()]) #find the closest neighbor with the similar color and merge the two
        parent[i] = j
        size[j] += size[i]
        total[j] += total[i]
        for m in neigh[i]:
            neigh[m].discard(i)
            if m != j:
                neigh[m].add(j)
                neigh[j].add(m)
        heapq.heappush(heap, (size[j], j))
        alive -= 1

    while not np.array_equal(parent[parent], parent):
        parent = parent[parent]
    _, out = np.unique(parent[comp], return_inverse=True)
    return out.reshape(cluster_map.shape)
