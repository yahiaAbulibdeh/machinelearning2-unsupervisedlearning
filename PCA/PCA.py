# -*- coding: utf-8 -*-

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA, KernelPCA

from google.colab import files
data = files.upload()

data = pd.read_csv('data_2_3.csv')

images = data.drop("label", axis=1).values

pca = PCA(n_components=2)

images = pca.fit_transform(images)

digit_2 = images[data['label'] == 2]
digit_3 = images[data['label'] == 3]


plt.scatter(digit_2[:, 0], digit_2[:, 1], label="Digit 2", color="blue")
plt.scatter(digit_3[:, 0], digit_3[:, 1], label="Digit 3", color="red")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Visualization of Handwritten Digits 2 and 3")
plt.legend()
plt.show()

pca = PCA(n_components=5)

images = data.drop('label', axis=1).values
images = pca.fit_transform(images)

digit_2 = images[data['label'] == 2]
digit_3 = images[data['label'] == 3]

for i in range(5) :
  for j in range(i+1, 5):
    plt.scatter(digit_2[:, i], digit_2[:, j], label="Digit 2", color="blue")
    plt.scatter(digit_3[:, i], digit_3[:, j], label="Digit 3", color="red")
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('PCA Visualization of Handwritten Digits 2 and 3')
    print('This is dimension', i, 'with dimension', j)
    plt.legend()
    plt.show()
    print('----------------------------------------------------------------------------------')

pca_kernel = KernelPCA(n_components=5, kernel='cosine', random_state=42, n_jobs=80)

images = data.drop('label', axis=1).values
images = pca_kernal.fit_transform(images)

digit_2 = images[data['label'] == 2]
digit_3 = images[data['label'] == 3]

for i in range(5) :
  for j in range(i+1, 5):
    plt.scatter(digit_2[:, i], digit_2[:, j], label="Digit 2", color="blue")
    plt.scatter(digit_3[:, i], digit_3[:, j], label="Digit 3", color="red")
    plt.xlabel('Principal Component 1')
    plt.ylabel('Principal Component 2')
    plt.title('PCA Visualization of Handwritten Digits 2 and 3')
    print('This is dimension', i, 'with dimension', j)
    plt.legend()
    plt.show()
    print('----------------------------------------------------------------------------------')

"""I used the "cosine" kernel that measures the cosine similarity between data points, the cosine kernel can effectively capture the similarity between digits based on their shapes and orientations, rather than the absolute pixel values, I tried to use linear at first but it was like the normal PCA, I also tried to use "sigmoid" but it's give me only one point, but in "poly" and "rbf" they give me a good seperate points in first dimensions but not in last dimensions, and the "precomputed" it give me an error, so I choices the "cosine".
The "n_jobs" suggests that the computation will be parallelized across 80 CPU cores - depends on 80 that I but it - .
And the "random_state" ensures that will that the same random choise will are made each time.
"""

