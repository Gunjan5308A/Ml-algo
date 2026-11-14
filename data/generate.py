import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split


#==============================================Data Generator==============================================================

def linear_data_generator(n_samples=100, n_features=1, noise=0.1, random_state=None):

    X, y = datasets.make_regression(n_samples=n_samples, 
                                    n_features=n_features, 
                                    noise=noise, 
                                    random_state=random_state)

    
    return X, y


#==============================================Classification Data Generator==============================================================


def classification_data_generator(n_samples=100, n_features=2, n_classes=2, random_state=None):

    X, y = datasets.make_classification(n_samples=n_samples,
                                        n_features=n_features,
                                        n_classes=n_classes,
                                        random_state=random_state)

    
    return X, y


#==============================================Clustering Data Generator==============================================================


def clustering_data_generator(n_samples=100, n_features=2, n_clusters=3, random_state=None):

    X, y = datasets.make_blobs(n_samples=n_samples,
                                n_features=n_features,
                                centers=n_clusters,
                                random_state=random_state)

    
    return X, y


#==============================================Non Linear Data Generator==============================================================

def generate_non_linear_data(n_samples=100, n_features=2, noise=0.1, random_state=None): 

    X, y = datasets.make_moons(
                                n_samples=n_samples,
                                noise=noise,
                                random_state=random_state,
                                )


    y = y.reshape(-1, 1)
    return X, y

