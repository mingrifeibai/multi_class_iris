import numpy as np
from src.binary_lr import BinaryLogisticRegression

class OneVsRest:
    def __init__(self, lr=0.1, max_iter=1000, lambda_=1e-4):
        self.lr = lr
        self.max_iter = max_iter
        self.lambda_ = lambda_
        self.classifiers = []
        self.classes_ = None
        self.losses = []

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.losses = []
        for c in self.classes_:
            y_bin = (y == c).astype(int)
            clf = BinaryLogisticRegression(lr=self.lr, max_iter=self.max_iter, lambda_=self.lambda_)
            clf.fit(X, y_bin)
            self.classifiers.append(clf)
            self.losses.append(clf.losses)

    def predict(self, X):
        probas = np.column_stack([clf.predict_proba(X) for clf in self.classifiers])
        return self.classes_[np.argmax(probas, axis=1)]


class OneVsOne:
    def __init__(self, lr=0.1, max_iter=1000, lambda_=1e-4):
        self.lr = lr
        self.max_iter = max_iter
        self.lambda_ = lambda_
        self.classifiers = []
        self.pairs = []
        self.classes_ = None
        self.losses = []

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        self.pairs = [(i, j) for i in range(n_classes) for j in range(i+1, n_classes)]
        self.losses = []
        for (i, j) in self.pairs:
            idx = np.where((y == self.classes_[i]) | (y == self.classes_[j]))[0]
            X_sub = X[idx]
            y_sub = y[idx]
            y_bin = (y_sub == self.classes_[i]).astype(int)  # i -> 1, j -> 0
            clf = BinaryLogisticRegression(lr=self.lr, max_iter=self.max_iter, lambda_=self.lambda_)
            clf.fit(X_sub, y_bin)
            self.classifiers.append(clf)
            self.losses.append(clf.losses)

    def predict(self, X):
        # 使用概率加权投票（soft voting），更稳健
        votes = np.zeros((X.shape[0], len(self.classes_)))
        for (i, j), clf in zip(self.pairs, self.classifiers):
            prob_i = clf.predict_proba(X)   # P(i)
            prob_j = 1.0 - prob_i           # P(j)
            votes[:, i] += prob_i
            votes[:, j] += prob_j
        return self.classes_[np.argmax(votes, axis=1)]


class SoftmaxRegression:
    def __init__(self, lr=0.1, max_iter=1000, lambda_=1e-4):
        self.lr = lr
        self.max_iter = max_iter
        self.lambda_ = lambda_
        self.W = None
        self.losses = []
        self.accuracies = []

    def _softmax(self, Z):
        expZ = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return expZ / np.sum(expZ, axis=1, keepdims=True)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))
        Y_onehot = np.eye(n_classes)[y]
        # 极小随机初始化
        self.W = np.random.randn(n_features, n_classes) * 0.01
        for epoch in range(self.max_iter):
            Z = X @ self.W
            Y_pred = self._softmax(Z)
            # 损失
            loss = -np.mean(np.sum(Y_onehot * np.log(Y_pred + 1e-8), axis=1))
            loss += 0.5 * self.lambda_ * np.sum(self.W ** 2)
            self.losses.append(loss)
            # 准确率
            acc = np.mean(np.argmax(Y_pred, axis=1) == y)
            self.accuracies.append(acc)
            # 梯度
            grad = (1/n_samples) * (X.T @ (Y_pred - Y_onehot)) + self.lambda_ * self.W
            self.W -= self.lr * grad

    def predict_proba(self, X):
        return self._softmax(X @ self.W)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)