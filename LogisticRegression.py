import numpy as np
import matplotlib.pyplot as plt

class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        # Learning hyperparameters
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations

        # Model parameters (weights and bias) will be created during fit
        self.weights = None
        self.bias = None

        # to store loss history for plotting / debugging
        self.cost_history = []

    def sigmoid(self, z):
        """Sigmoid activation: maps real numbers to (0,1)"""
        return 1 / (1 + np.exp(-z))

    def compute_cost(self, y_true, y_pred):
        """
        cost = - (1/m) * Σ [ y*log(y_pred) + (1-y)*log(1-y_pred) ]
        We add a small epsilon to avoid log(0).
        """
        m = len(y_true)
        eps = 1e-9
        cost = -(1 / m) * np.sum(y_true * np.log(y_pred + eps) + (1 - y_true) * np.log(1 - y_pred + eps))
        return cost

    def compute_gradients(self, X, y_true, y_pred):
        """
        dw = (1/m) * X^T (y_pred - y_true)
        db = (1/m) * sum(y_pred - y_true)
        """
        m = X.shape[0]
        error = y_pred - y_true  # shape (m,)
        dw = (1 / m) * np.dot(X.T, error)  # shape (n_features,)
        db = (1 / m) * np.sum(error)       # scalar
        return dw, db

    def fit(self, X, y):
        """
        Train weights and bias using gradient descent.
        X: shape (m, n_features)
        y: shape (m,) with values 0 or 1
        """
        m, n = X.shape
        # initialize parameters
        self.weights = np.ones(n)
        self.bias = 0.5


        print("=" * 70)
        print("TRAINING LOGISTIC REGRESSION")
        print("=" * 70)
        print(f"Dataset: {m} samples, {n} features")
        print(f"Learning Rate: {self.learning_rate}")
        print(f"Iterations: {self.n_iterations}")
        print("-" * 70)

        for i in range(self.n_iterations):
            # linear model: z = Xw + b
            z = np.dot(X, self.weights) + self.bias  # shape (m,)
            # apply sigmoid to get probabilities
            y_pred = self.sigmoid(z)  # shape (m,)

            # compute and store cost
            cost = self.compute_cost(y, y_pred)
            self.cost_history.append(cost)

            # compute gradients
            dw, db = self.compute_gradients(X, y, y_pred)

            # update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if i % 100 == 0 or i == self.n_iterations - 1:
                print(f"Iteration {i:4d} | Cost: {cost:.6f}")

        print("=" * 70)
        print("TRAINING COMPLETED")
        print(f"Final Cost: {self.cost_history[-1]:.6f}")
        print(f"Learned Weights: {self.weights}")
        print(f"Learned Bias: {self.bias:.6f}")
        print("=" * 70)

    def predict_proba(self, X):
        """
        Return predicted probabilities for class 1.
        """
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)

    def predict(self, X, threshold=0.5):
        """
        Return binary predictions (0 or 1) using threshold (default 0.5).
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)

    def score(self, X, y):
        """
        Simple accuracy score: fraction of correct predictions.
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == y)




np.random.seed(42)
X = 2 * np.random.rand(100, 1)            # 100 samples, 1 feature
# create a continuous target (like your linear example), then binarize
y_cont = 3 * X.squeeze() + 4 + np.random.randn(100)
# convert to binary labels using median threshold (0/1)
y = (y_cont > np.median(y_cont)).astype(int)

# instantiate and train
model = LogisticRegression(learning_rate=0.5, n_iterations=1000)
model.fit(X, y)

# predictions & score
y_proba = model.predict_proba(X)
y_pred = model.predict(X)
acc = model.score(X, y)
print(f"Accuracy: {acc:.4f}")

# plotting: points, probability curve and decision boundary (for 1D)
# sort X for smoother plotting
order = np.argsort(X.squeeze())
X_sorted = X.squeeze()[order]
proba_sorted = y_proba[order]

plt.figure(figsize=(8, 5))
plt.scatter(X[y==0], y[y==0], label="Class 0 (actual)", marker='o', alpha=0.7)
plt.scatter(X[y==1], y[y==1], label="Class 1 (actual)", marker='s', alpha=0.7)
plt.plot(X_sorted, proba_sorted, color='red', linewidth=2, label='Predicted Probability')
# decision boundary: solve w*x + b = 0  => x = -b / w (works when single feature)
if model.weights.shape[0] == 1 and abs(model.weights[0]) > 1e-9:
    db = -model.bias / model.weights[0]
    plt.axvline(x=db, color='green', linestyle='--', label=f'Decision boundary x={db:.3f}')
plt.xlabel("X (feature)")
plt.ylabel("Probability / Class")
plt.title("Logistic Regression (1D) — Probabilities & Decision Boundary")
plt.legend()
plt.ylim(-0.1, 1.1)
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(model.cost_history)
plt.title("Cost (Log Loss) over iterations")
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.show()



