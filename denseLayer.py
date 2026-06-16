import numpy as np
import sys


class DenseLayer:
    def __init__(self, input_dim, output_dim, activation='sigmoid'):
        self.activation = activation
        self.weights = np.random.rand(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.biases = np.zeros((1, output_dim))

        self.m_b = np.zeros_like(self.biases)
        self.v_b = np.zeros_like(self.biases)
        self.m_W = np.zeros_like(self.weights)
        self.v_W = np.zeros_like(self.weights)
        self.t = 0
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-8
        self.learning_rate = 0.001
        self.input_data = None
        self.z = None
        self.output = None
    
    def forward(self, input_data):
        self.input_data = input_data

        #Z = X*W + b
        self.z = np.dot(input_data, self.weights) + self.biases

        if self.activation == 'sigmoid':
            self.output = 1 / (1 + np.exp(-self.z))
        elif self.activation == 'softmax':
            shiftz = self.z - np.max(self.z, axis=1, keepdims=True)
            exps = np.exp(shiftz)
            self.output = exps / np.sum(exps, axis=1, keepdims=True)

        return self.output

    def backward(self, dA, learning_rate):
        m = self.input_data.shape[0]

        #activation derivative
        if self.activation == 'sigmoid':
            dZ = dA * (self.output * (1 - self.output))

        elif self.activation == 'softmax':
            dZ = dA

        #gradient
        dW = np.dot(self.input_data.T, dZ)/m
        db = np.sum(dZ, axis=0, keepdims=True)/m

        #gradient for previous layer
        # dA_prev = np.dot(dZ, self.weights.T)

        #adam optimizer

        #momentum
        self.m_W = self.beta1 * self.m_W + (1 - self.beta1) * dW
        self.m_b = self.beta1 * self.m_b + (1 - self.beta1) * db
        #RMS
        self.v_W = self.beta2 * self.v_W + (1 - self.beta2) * (dW ** 2)
        self.v_b = self.beta2 * self.v_b + (1 - self.beta2) * (db ** 2)
        self.t += 1
        #biases update
        m_W_hat = self.m_W / (1 - self.beta1 ** self.t)
        m_b_hat = self.m_b / (1 - self.beta1 ** self.t)

        v_W_hat = self.v_W / (1 - self.beta2 ** self.t)
        v_b_hat = self.v_b / (1 - self.beta2 ** self.t)
        #update parameters

        self.weights -= learning_rate * m_W_hat / (np.sqrt(v_W_hat) + self.epsilon)
        self.biases -= learning_rate * m_b_hat / (np.sqrt(v_b_hat) + self.epsilon)
        # self.weights -= learning_rate * dW
        # self.biases -= learning_rate * db

        # backpropagation
        dA_prev = np.dot(dZ, self.weights.T)

        return dA_prev