import numpy as np
import matplotlib.pyplot as plt

class LogisticRegressionScratch:
    
    def __init__(self, learning_rate=0.01, n_iterations=1000, verbose=True):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.verbose = verbose
        self.weights = None
        self.bias = None
        self.cost_history = []
    
    def sigmoid(self, z):
       
        # Clip values to prevent overflow in exp()
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def compute_cost(self, y_true, y_pred):
       
        m = len(y_true)
        epsilon = 1e-15  # Small number to prevent log(0)
        
        # Clip predictions to avoid log(0)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Binary cross-entropy formula
        cost = -1/m * np.sum(
            y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)
        )
        
        return cost
    
    def compute_gradients(self, X, y_true, y_pred):
        
        m = X.shape[0]  # Number of training examples
        
        # Error term: difference between predictions and true labels
        error = y_pred - y_true
        
        # Gradient for weights: average of (error * features)
        dw = (1/m) * np.dot(X.T, error)
        
        # Gradient for bias: average of errors
        db = (1/m) * np.sum(error)
        
        return dw, db
    
    def fit(self, X, y):
        m, n = X.shape  # m = samples, n = features
        
        # Initialize parameters to zero
        self.weights = np.zeros(n)
        self.bias = 0
        
        if self.verbose:
            print("=" * 70)
            print("TRAINING LOGISTIC REGRESSION")
            print("=" * 70)
            print(f"Samples: {m}, Features: {n}")
            print(f"Learning Rate: {self.learning_rate}")
            print(f"Iterations: {self.n_iterations}")
            print("-" * 70)
        
        # Gradient Descent Loop
        for i in range(self.n_iterations):
            # ===== FORWARD PASS =====
            # Compute linear combination: z = w·x + b
            z = np.dot(X, self.weights) + self.bias
            
            # Apply sigmoid to get probabilities
            y_pred = self.sigmoid(z)
            
            # ===== COMPUTE COST =====
            cost = self.compute_cost(y, y_pred)
            self.cost_history.append(cost)
            
            # ===== BACKWARD PASS =====
            # Compute gradients
            dw, db = self.compute_gradients(X, y, y_pred)
            
            # ===== UPDATE PARAMETERS =====
            # Move weights in opposite direction of gradient
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Print progress
            if self.verbose and (i % 100 == 0 or i == self.n_iterations - 1):
                print(f"Iteration {i:4d} | Cost: {cost:.6f}")
        
        if self.verbose:
            print("=" * 70)
            print("TRAINING COMPLETED")
            print(f"Final Cost: {self.cost_history[-1]:.6f}")
            print("=" * 70)
    
    def predict_proba(self, X):
       
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)
    
    def predict(self, X, threshold=0.5):
        
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)
    
    def score(self, X, y):
        
        predictions = self.predict(X)
        return np.mean(predictions == y)

def create_sample_data():
    
    np.random.seed(42)
    
    # Class 0: centered around (-2, -2)
    X_class0 = np.random.randn(100, 2) * 0.8 + np.array([-2, -2])
    
    # Class 1: centered around (2, 2)
    X_class1 = np.random.randn(100, 2) * 0.8 + np.array([2, 2])
    
    # Combine
    X = np.vstack([X_class0, X_class1])
    y = np.hstack([np.zeros(100), np.ones(100)])
    
    # Shuffle
    shuffle_idx = np.random.permutation(200)
    X = X[shuffle_idx]
    y = y[shuffle_idx]
    
    return X, y

# Create dataset
X_train, y_train = create_sample_data()

print("\n" + "=" * 70)
print("LOGISTIC REGRESSION ALGORITHM DEMONSTRATION")
print("=" * 70)

# Train model
model = LogisticRegressionScratch(learning_rate=0.1, n_iterations=1000, verbose=True)
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_train, y_train)
print(f"\nTraining Accuracy: {accuracy:.2%}")

# Make predictions
sample_predictions = model.predict(X_train[:5])
sample_probabilities = model.predict_proba(X_train[:5])

print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)
for i in range(5):
    print(f"Sample {i+1}: Features={X_train[i]}, "
          f"Probability={sample_probabilities[i]:.4f}, "
          f"Predicted={sample_predictions[i]}, "
          f"Actual={int(y_train[i])}")

fig, axes = plt.subplots(2, 2, figsize=(14, 12))



# Plot 2: Cost Function Over Iterations
ax2 = axes[0, 1]
ax2.plot(model.cost_history, linewidth=2, color='darkblue')
ax2.set_xlabel('Iteration', fontsize=12)
ax2.set_ylabel('Cost (Binary Cross-Entropy)', fontsize=12)
ax2.set_title('Step 4: Gradient Descent Convergence', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.text(0.5, 0.95, 'Cost decreases as model learns', 
         transform=ax2.transAxes, ha='center', va='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 3: Sigmoid Function
ax3 = axes[1, 0]
z = np.linspace(-10, 10, 200)
sigmoid_vals = model.sigmoid(z)
ax3.plot(z, sigmoid_vals, linewidth=3, color='green')
ax3.axhline(y=0.5, color='red', linestyle='--', linewidth=2, label='Threshold = 0.5')
ax3.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
ax3.fill_between(z, 0, sigmoid_vals, where=(sigmoid_vals >= 0.5), alpha=0.2, color='blue', label='Class 1')
ax3.fill_between(z, 0, sigmoid_vals, where=(sigmoid_vals < 0.5), alpha=0.2, color='red', label='Class 0')
ax3.set_xlabel('z (Linear Prediction)', fontsize=12)
ax3.set_ylabel('σ(z) (Probability)', fontsize=12)
ax3.set_title('Step 1: Sigmoid Activation Function', fontsize=14, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)



plt.tight_layout()
plt.show()

print("\n" + "=" * 70)
print("ALGORITHM COMPLETE!")
print("=" * 70)