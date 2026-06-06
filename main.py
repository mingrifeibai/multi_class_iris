import os
from src.data_loader import load_iris_data
from src.train import train_and_evaluate
from src.plot import plot_softmax_curves, plot_ovr_losses, plot_ovo_losses

def main():
    data_path = os.path.join('data', 'iris.data')
    X_train, X_test, y_train, y_test, class_names = load_iris_data(
        data_path, test_size=0.2, random_state=42
    )
    print("Class names:", class_names)
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

    results = train_and_evaluate(X_train, y_train, X_test, y_test, lr=0.5, max_iter=5000, lambda_=1e-6 )  # 使用默认最优参数

    print("\nFinal Test Accuracies:")
    for name, res in results.items():
        print(f"{name}: {res['accuracy']:.4f}")

    # 绘图
    softmax_model = results['Softmax']['model']
    plot_softmax_curves(softmax_model)

    ovr_model = results['OvR']['model']
    plot_ovr_losses(ovr_model, class_names)

    ovo_model = results['OvO']['model']
    plot_ovo_losses(ovo_model, class_names)

if __name__ == '__main__':
    main()