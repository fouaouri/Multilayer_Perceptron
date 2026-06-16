import sys
import numpy as np
import pandas as pd
from denseLayer import DenseLayer
import matplotlib.pyplot as plt

def plot_curves(train_loss, val_loss, train_acc, val_acc):
    epochs = range(len(train_loss))

    # Loss curve
    plt.figure()
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")
    plt.title("Loss Curve")
    plt.legend()
    # Accuracy curve
    plt.figure()
    plt.plot(epochs, train_acc, label="Train Accuracy")
    plt.plot(epochs, val_acc, label="Validation Accuracy")
    plt.title("Accuracy Curve")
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

def save_model(network, filename):
    params = {}

    for i, layer in enumerate(network):
        params[f"W{i}"] = layer.weights
        params[f"b{i}"] = layer.biases
        params[f"activation{i}"] = layer.activation
    np.savez(filename, **params)
    print(f"> saving model './{filename}' to disk...")
    
def load_model(network, filename):
    data = np.load(filename, allow_pickle=True)

    for i, layer in enumerate(network):
        layer.weights = data[f"W{i}"]
        layer.biases = data[f"b{i}"]

    print("Model loaded successfully.")

train_loss_history = []
train_acc_history = []

val_loss_history = []
val_acc_history = []

def main():
    if(len(sys.argv) != 3):
        print("Error, enter the data path")
        return
    data_path_train = sys.argv[1]
    data_path_val = sys.argv[2]
    network = [
        DenseLayer(input_dim=30, output_dim=64, activation='sigmoid'),
        DenseLayer(input_dim=64, output_dim=32, activation='sigmoid'),
        DenseLayer(input_dim=32, output_dim=16, activation='sigmoid'),
        DenseLayer(input_dim=16, output_dim=2, activation='softmax')
    ]

    print(f"network was initialized with {len(network)} layers successfully.")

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
    print(f"x_train shape : {X.shape}")
    print(f"x_valid shape : {X_val.shape}")
    best_val_loss = float('inf')
    patience = 50
    counter = 0
    for epoch in range(epochs):
        #forward
        output = X
        for layer in network:
            output = layer.forward(output)
            # print("prediction shape : ", output.shape)
        # print(output[:5])

        #log loss
        log_loss = categorical_cross_entropy(y_onehot, output)
        train_loss_history.append(log_loss)
        '''Compute accuracy without training'''

        #accuracy
        prediction = np.argmax(output, axis=1)
        # print("prediction : ", prediction)
        accuracy = np.mean(prediction == y)
        train_acc_history.append(accuracy)
        # print("accuracy : ", accuracy)
        # print("log loss : ", log_loss)

        #backword
        dA = output - y_onehot
        for layer in reversed(network):
            dA = layer.backward(dA, learning_rate)

        #progress

        val_loss, val_acc = evaluate(network, X_val, y_val)
        val_loss_history.append(val_loss)
        val_acc_history.append(val_acc)
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch}/{epochs} - loss: {log_loss:.4f} - val_loss: {val_loss:.4f} - acc: {accuracy:.4f} - val_acc: {val_acc:.4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            counter = 0
            save_model(network, "model.npz")
        else:
            counter += 1

        if counter >= patience:
            print("Early stopping")
            break
    history = pd.DataFrame({
        "train_loss": train_loss_history,
        "train_acc": train_acc_history,
        "val_loss": val_loss_history,
        "val_acc": val_acc_history
    })

    history.to_csv("training_history.csv", index=False)
    plot_curves( train_loss_history, val_loss_history, train_acc_history, val_acc_history)
    # save_model(network, "model.npz")

    # data = np.load("model.npz", allow_pickle=True)

    # print(data.files)
    # for key in data.files:
    #     print(key, data[key])
if __name__ == "__main__":
    main()