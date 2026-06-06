from src.multiclass import OneVsRest, OneVsOne, SoftmaxRegression
from sklearn.metrics import accuracy_score

def train_and_evaluate(X_train, y_train, X_test, y_test,
                       lr=0.1, max_iter=1000, lambda_=1e-4):
    models = {
        'OvR': OneVsRest(lr=lr, max_iter=max_iter, lambda_=lambda_),
        'OvO': OneVsOne(lr=lr, max_iter=max_iter, lambda_=lambda_),
        'Softmax': SoftmaxRegression(lr=lr, max_iter=max_iter, lambda_=lambda_)
    }
    results = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = {
            'model': model,
            'accuracy': acc
        }
        print(f"{name} Test Accuracy: {acc:.4f}")
    return results