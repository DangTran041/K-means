import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt


train_path = r"D:\IT\Computational thinking\kmeans\fashion mnist\archive\fashion-mnist_train.csv"
test_path  = r"D:\IT\Computational thinking\kmeans\fashion mnist\archive\fashion-mnist_test.csv"

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)


X_train = train.drop("label", axis=1)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)


pca_50 = PCA(n_components=50, random_state=42)
X_pca50 = pca_50.fit_transform(X_scaled)

wcss = []
K_range = range(2, 15)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X_pca50)
    wcss.append(km.inertia_)

plt.figure(figsize=(7,4))
plt.plot(K_range, wcss, marker='o')
plt.title("Elbow Method (Fashion MNIST)")
plt.xlabel("Number of Clusters K")
plt.ylabel("WCSS")
plt.grid(True)
plt.savefig("fashionmnist_elbow.png", dpi=300)
plt.show()

kmeans = KMeans(n_clusters=10, random_state=42)
labels = kmeans.fit_predict(X_pca50)

pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_pca50)

plt.figure(figsize=(8,6))
plt.scatter(X_2d[:, 0], X_2d[:, 1], c=labels, cmap='tab10', s=5)
plt.title("K-Means Clustering on Fashion MNIST (PCA 2D)")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")
plt.grid(True)
plt.savefig("fashionmnist_pca.png", dpi=300)
plt.show()
