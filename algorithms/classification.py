
#============================================== KNN ==============================================

def train_knn(X_train, y_train, n_neighbors=5):

    code = f"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", KNeighborsClassifier(
        n_neighbors={n_neighbors}
    ))
])

model.fit({X_train}, {y_train})
"""
    return code


#============================================== Decision Tree ==============================================

def train_decision_tree(
    X_train,
    y_train,
    criterion="gini",
    max_depth=None
):

    code = f"""
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(
    criterion={criterion!r},
    max_depth={max_depth!r},
    random_state=0
)

model.fit({X_train}, {y_train})
"""
    return code


#============================================== Random Forest ==============================================

def train_random_forest(
    X_train,
    y_train,
    n_estimators=100,
    criterion="gini",
    max_depth=None
):

    code = f"""
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators={n_estimators},
    criterion={criterion!r},
    max_depth={max_depth!r},
    random_state=0
)

model.fit({X_train}, {y_train})
"""
    return code


#============================================== Gradient Boosting ==============================================

def train_gradient_boosting(
    X_train,
    y_train,
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3
):

    code = f"""
from sklearn.ensemble import GradientBoostingClassifier

model = GradientBoostingClassifier(
    n_estimators={n_estimators},
    learning_rate={learning_rate},
    max_depth={max_depth},
    random_state=0
)

model.fit({X_train}, {y_train})
"""
    return code


#============================================== SVM ==============================================

def train_svm(
    X_train,
    y_train,
    kernel="linear",
    C=1.0
):

    code = f"""
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel={kernel!r},
        C={C}
    ))
])

model.fit({X_train}, {y_train})
"""
    return code


#============================================== Naive Bayes ==============================================

def train_naive_bayes(
    X_train,
    y_train,
    model_type="gaussian"
):

    models = {
        "gaussian": "GaussianNB",
        "multinomial": "MultinomialNB",
        "bernoulli": "BernoulliNB"
    }

    if model_type not in models:
        raise ValueError(
            "Choose gaussian, multinomial, or bernoulli."
        )

    estimator = models[model_type]

    code = f"""
from sklearn.naive_bayes import {estimator}

model = {estimator}()

model.fit({X_train}, {y_train})
"""

    return code
