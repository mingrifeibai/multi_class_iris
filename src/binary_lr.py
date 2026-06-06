import numpy as np

class BinaryLogisticRegression:
    def __init__(self, lr=0.1, max_iter=1000, lambda_=1e-4):
        self.lr = lr
        self.max_iter = max_iter
        self.lambda_ = lambda_
        self.w = None
        self.losses = []

    def _sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.losses = []
        for epoch in range(self.max_iter):
            z = X @ self.w
            h = self._sigmoid(z)
            loss = -np.mean(y * np.log(h + 1e-8) + (1-y) * np.log(1 - h + 1e-8))
            loss += 0.5 * self.lambda_ * np.dot(self.w, self.w)
            self.losses.append(loss)
            grad = (1/n_samples) * (X.T @ (h - y)) + self.lambda_ * self.w
            self.w -= self.lr * grad
            # 可选打印前几轮和后几轮损失
            # if epoch % 200 == 0: print(f"epoch {epoch}, loss {loss:.4f}")

    def predict_proba(self, X):
        return self._sigmoid(X @ self.w)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)