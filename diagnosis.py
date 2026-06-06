import numpy as np
from src.data_loader import load_iris_data
from src.multiclass import SoftmaxRegression

X_train, X_test, y_train, y_test, class_names = load_iris_data('data/iris.data')

# 使用多个学习率测试，观察收敛情况
for lr in [0.05, 0.1, 0.3, 0.5]:
    print(f"\n--- Testing lr={lr} ---")
    model = SoftmaxRegression(lr=lr, max_iter=500, lambda_=1e-6)  # 几乎无正则
    model.fit(X_train, y_train)

    # 打印损失和训练集准确率变化
    loss_start = model.losses[0]
    loss_end = model.losses[-1]
    acc_train = model.accuracies[-1]
    y_pred = model.predict(X_test)
    acc_test = np.mean(y_pred == y_test)

    print(f"  Loss: {loss_start:.4f} -> {loss_end:.4f}")
    print(f"  Train Acc: {acc_train:.4f}, Test Acc: {acc_test:.4f}")

    # 打印每100轮的损失（观察下降趋势）
    print("  Loss every 100 epochs:", [f"{model.losses[i]:.4f}" for i in range(0, 500, 100)])