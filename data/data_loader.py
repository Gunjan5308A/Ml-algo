import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess_data(data, target_column, test_size=0.2, random_state=42):

    data = pd.read_csv(data)
    x = data.drop(columns=[target_column])
    y = data[target_column]

    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=random_state)


    return X_train, X_test, y_train, y_test

def numerize_data(data, type):
    if type == 'one_hot':
        data = pd.get_dummies(data)

    elif type == 'label':
        le = LabelEncoder()
        for column in data.columns:
            if data[column].dtype == 'object':
                data[column] = le.fit_transform(data[column])
    return data
