import matplotlib.pyplot as plt
import numpy as np

def plot_softmax_curves(softmax_model, save_path='softmax_curves.png'):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(softmax_model.losses)
    axes[0].set_title('Softmax Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[1].plot(softmax_model.accuracies)
    axes[1].set_title('Softmax Training Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()

def plot_ovr_losses(ovr_model, class_names, save_path='ovr_losses.png'):
    plt.figure(figsize=(8, 5))
    for i, losses in enumerate(ovr_model.losses):
        plt.plot(losses, label=f'{class_names[i]} vs Rest')
    plt.title('OvR Binary Classifiers Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(save_path)
    plt.show()

def plot_ovo_losses(ovo_model, class_names, save_path='ovo_losses.png'):
    plt.figure(figsize=(8, 5))
    for (i, j), losses in zip(ovo_model.pairs, ovo_model.losses):
        plt.plot(losses, label=f'{class_names[i]} vs {class_names[j]}')
    plt.title('OvO Binary Classifiers Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(save_path)
    plt.show()