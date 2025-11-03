import numpy as np
import matplotlib.pyplot as plt

class LinearRegression:
    def __init__ (self, learning_rate = 0.01, n_iteration = 1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iteration
        self.weights = None
        self.bias = None
        self.cost_history = [] # empty list to track costever time

    
    def compute_cost(self, y_true, y_pred):

        """Calculate Mean Squared Error (MSE) cost function.
        Formula: MSE = (1/2m) * Σ(y_pred - y_true)²"""
        
        m = len(y_true)
        error = y_pred - y_true
        cost = (1 / (2 * m)) * np.sum(error ** 2)
        return cost

    def compute_gradients(self, X, y_true, y_pred):
        m = X.shape[0]      # m is the number of rows in X
        error = y_pred - y_true
        dw = (1 / m) * np.dot(X.T, error)   # Gradiant for weights
        db = (1 / m) * np.sum(error)      # Gradiant for bias
        return dw, db

    def fit(self, X, y):
        m, n = X.shape     # m = number of samples, n = number of features
        self.weights = np.zeros(n)  # initialize weight vector of length n to zeros.  
        self.bias = 1

        print("=" * 70)
        print("TRAINING LINEAR REGRESSION")
        print("=" * 70)
        print(f"Dataset: {m} samples, {n} features")
        print(f"Learning Rate: {self.learning_rate}")
        print(f"Iterations: {self.n_iterations}")
        print("-" * 70)

        for i in range(self.n_iterations):     
            y_pred = np.dot(X, self.weights) + self.bias
            cost = self.compute_cost(y, y_pred)
            self.cost_history.append(cost)
            dw, db = self.compute_gradients(X, y, y_pred)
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

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        return r2
    
    np.random.seed(42)
X = 2 * np.random.rand(100, 1)     # 100 samples, 1 feature
y = 3 * X.squeeze() + 4 + np.random.randn(100)  # Add random noise


model = LinearRegression(learning_rate=0.05, n_iteration=1000)
model.fit(X, y)


y_pred = model.predict(X)


r2 = model.score(X, y)
print(f"R² Score: {r2:.4f}")


plt.figure(figsize=(8, 5))
plt.scatter(X, y, color="blue", label="Actual Data")
plt.plot(X, y_pred, color="red", linewidth=2, label="Predicted Line")
plt.title("Linear Regression Fit")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(model.cost_history, color="green")
plt.title("Cost Function Convergence")
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.show()
