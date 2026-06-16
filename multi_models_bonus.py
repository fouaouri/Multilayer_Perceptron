import sys
import numpy as np
import pandas as pd
from denseLayer import DenseLayer
import matplotlib.pyplot as plt


def build_large_model():
    return [
        DenseLayer(30, 64, activation='sigmoid'),
        DenseLayer(64, 32, activation='sigmoid'),
        DenseLayer(32, 16, activation='sigmoid'),
        DenseLayer(16, 2, activation='softmax')
    ]

def build_small_model():
    return [
        DenseLayer(30, 16, activation='sigmoid'),
        DenseLayer(16, 2, activation='softmax')
    ]


def train_model(network, X, y, X_val, y_val, epochs, lr):
    train_loss_history = []
    train_acc_history = []
    val_loss_history = []
    val_acc_history = []

    y_onehot = np.eye(2)[y]

    best_val_loss = float('inf')
    patience = 50
    counter = 0

    for epoch in range(epochs):

        # forward
        output = forward_pass(network, X)

        loss = categorical_cross_entropy(y_onehot, output)
        train_loss_history.append(loss)

        preds = np.argmax(output, axis=1)
        acc = np.mean(preds == y)
        train_acc_history.append(acc)

        # backward
        dA = output - y_onehot
        for layer in reversed(network):
            dA = layer.backward(dA, lr)

        # validation
        val_loss, val_acc = evaluate(network, X_val, y_val)
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)

        if epoch % 10 == 0:
            print(f"epoch {epoch} | loss {loss:.4f} | val_loss {val_loss:.4f} | acc {acc:.4f} | val_acc {val_acc:.4f}")

        # early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            counter = 0
        else:
            counter += 1

        if counter >= patience:
            print("Early stopping")
            break

    return train_loss_history, val_loss_history, train_acc_history, val_acc_history

def plot_compare(big_hist, small_hist):
    big_train_loss, big_val_loss, big_train_acc, big_val_acc = big_hist
    small_train_loss, small_val_loss, small_train_acc, small_val_acc = small_hist

    # LOSS
    plt.figure()
    plt.plot(big_train_loss, label="Big Train Loss")
    plt.plot(big_val_loss, label="Big Val Loss")
    plt.plot(small_train_loss, label="Small Train Loss")
    plt.plot(small_val_loss, label="Small Val Loss")
    plt.title("Loss Comparison")
    plt.legend()

    # ACCURACY
    plt.figure()
    plt.plot(big_train_acc, label="Big Train Acc")
    plt.plot(big_val_acc, label="Big Val Acc")
    plt.plot(small_train_acc, label="Small Train Acc")
    plt.plot(small_val_acc, label="Small Val Acc")
    plt.title("Accuracy Comparison")
    plt.legend()

    plt.show()

def data_cleaning(dataFrame):
    dataFrame[1] = dataFrame[1].map({
        'M' : 1,
        'B' : 0
    })

def categorical_cross_entropy(y_true, y_pred):
    exp = 1e-15
    y_pred = np.clip(y_pred, exp, 1 - exp)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))

def forward_pass(network, X):
    output = X
    for layer in network:
        output = layer.forward(output)
    return output

def evaluate(network, X, y):
    output = forward_pass(network, X)

    predictions = np.argmax(output, axis=1)

    acc = np.mean(predictions == y)

    loss = categorical_cross_entropy(np.eye(2)[y], output)

    return loss, acc

def main():
    if(len(sys.argv) != 3):
        print("Error, enter the data path")
        return
    data_path_train = sys.argv[1]
    data_path_val = sys.argv[2]

    df_train = pd.read_csv(data_path_train, header=None)
    df_val = pd.read_csv(data_path_val, header=None)
    data_cleaning(df_train)
    data_cleaning(df_val)
    y = df_train[1].values
    X = df_train.drop(columns=[0, 1]).values
    y_val, X_val = df_val[1].values, df_val.drop(columns=[0, 1]).values
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    X = (X - mean) / std
    X_val = (X_val - X_val.mean(axis=0)) / (X_val.std(axis=0) + 1e-8)

    epochs = 10000
    learning_rate = 0.001
    y_onehot = np.eye(2)[y]

    #training loop
    model_big = build_large_model()
    model_small = build_small_model()

    print("Training BIG model...")
    big_hist = train_model(model_big, X, y, X_val, y_val, epochs, learning_rate)

    print("Training SMALL model...")
    small_hist = train_model(model_small, X, y, X_val, y_val, epochs, learning_rate)
    plot_compare(big_hist, small_hist)

if __name__ == "__main__":
    main()