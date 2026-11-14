from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn import naive_bayes
from sklearn import svm


scaler = StandardScaler()

def train_knn(X_train, y_train, n_neighbors=5):
    
    X_scaled = scaler.fit_transform(X_train)

    clf = KNeighborsClassifier(n_neighbors=n_neighbors)
    clf = clf.fit(X_scaled, y_train)

    return clf

def train_decision_tree(X_train, y_train, criterion='gini', max_depth=None):

    X_scalled = scaler.fit_transform(X_train)
    clf = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth, random_state=0)   
    clf = clf.fit(X_scalled, y_train)

    return clf

def train_random_forest(X_train, y_train, n_estimators=100, criterion='gini', max_depth=None):

    X_scaled = scaler.fit_transform(X_train)

    clf = RandomForestClassifier(n_estimators=n_estimators, criterion=criterion, max_depth=max_depth, random_state=0)
    clf = clf.fit(X_scaled, y_train)

    return clf

def train_gradient_boosting(X_train, y_train, n_estimators=100, learning_rate=0.1, max_depth=3):

    X_scaled = scaler.fit_transform(X_train)
    clf = GradientBoostingClassifier(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth, random_state=0)
    clf = clf.fit(X_scaled, y_train)

    return clf

def train_svm(X_train, y_train, kernel='linear', C=1.0):
    
    X_scaled = scaler.fit_transform(X_train)
    clf = svm.SVC(kernel=kernel, C=C, random_state=0)
    clf = clf.fit(X_scaled, y_train)

    return clf

def train_naive_bayes(X_train, y_train, model_type='gaussian'):
    X_scaled = scaler.fit_transform(X_train)

    if model_type == 'gaussian':
        clf = naive_bayes.GaussianNB()
    elif model_type == 'multinomial':
        clf = naive_bayes.MultinomialNB()
    elif model_type == 'bernoulli':
        clf = naive_bayes.BernoulliNB()
    else:
        raise ValueError("Invalid model_type. Choose from 'gaussian', 'multinomial', or 'bernoulli'.")

    clf = clf.fit(X_scaled, y_train)

    return clf


