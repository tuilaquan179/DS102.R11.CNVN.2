import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score

class SVM:
    def __init__(self, C: float = 1.0, epochs: int = 20, lr: float = 1e-6):
        self.W = None
        self.bias = None

        self.C = C
        self.epochs = epochs
        self.lr = lr

    def fit(self, X: np.ndarray, y: np.ndarray):
        N, dim = X.shape
        self.W = np.zeros((dim, ))
        self.bias = 0.0

        for epoch in range(self.epochs):
            index = np.random.permutation(N)
            X_shuffled = X[index]
            y_shuffled = y[index]

            pbar = tqdm(range(N), desc=f"Epoch {epoch}")
            for ith in pbar:
                x = X_shuffled[ith]
                a = y_shuffled[ith]
                y_predict = x @ self.W + self.bias

                dW = None
                db = None
                if a*y_predict >= 1:
                    dW = self.W
                    db = 0.0
                else:
                    dW = self.W + self.C * (-a * x)
                    db = self.C * (-a)

                self.W = self.W - dW * self.lr
                self.bias = self.bias - db * self.lr

                loss = self.loss_fn(y_predict, a)
                pbar.set_postfix({
                    "loss": loss
                })

    def loss_fn(self, y_hat: np.ndarray, y: np.ndarray):
        return 0.5 * self.W.T @ self.W + self.C * np.where(1 - y*y_hat < 0, 0, 1 - y*y_hat).sum()

    def predict(self, X: np.ndarray):
        y_predict = X @ self.W + self.bias # (N, )
        return y_predict

    def evaluate(self, X: np.ndarray, y: np.ndarray):
        y_hat = self.predict(X)
        y_hat = np.where(y_hat > 0, 1, -1)

        P = precision_score(y, y_hat)
        R = recall_score(y, y_hat)
        F1 = f1_score(y, y_hat)
        return {
            "Precision": P,
            "Recall": R,
            "F1": F1
        }