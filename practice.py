import numpy as np
import matplotlib.pyplot as plt

x = np.array([1,2,3,4,5,6,7,8,9,10])
y = 2 * x  # make y consistent with x (for example y = 2*x)

# initialize parameter
w = 0.00
b = 0.0
learning_rate = 0.01
iterations = 1000

###### Define function

def predict(X, w, b):
    return w * X + b

### Cost function ( Mean Square error)
def compute_cost(X, y, w, b):
    m = len(y)
    y_pred = predict(X, w, b)
    error = y_pred - y
    cost = (1 / (2 * m)) * np.sum(error ** 2)
    return cost

#### gradient descent

def gradient_descent(X, y, w, b, learning_rate, iterations):
    m = len(y)
    cost_history = []

    for i in range(iterations):
        y_pred = predict(X, w, b)

        ## compute gradient
        dw = (1 / m) * np.sum((y_pred - y) * X)
        db = (1 / m) * np.sum(y_pred - y)

        ## update parameter
        w = w - learning_rate * dw
        b = b - learning_rate * db

        # store cost
        cost = compute_cost(X, y, w, b)
        cost_history.append(cost)

        # Print progress
        if i % 100 == 0:
            print(f"Iteration {i:4d} | Cost: {cost:.6f} | w: {w:.4f}, b: {b:.4f}")

    return w, b, cost_history

# train the model
w, b, cost_history = gradient_descent(x, y, w, b, learning_rate, iterations)
print("\nTraining completed!")
print(f"Final weight (w): {w:.4f}")
print(f"Final bias (b): {b:.4f}")

# plot result
y_pred = predict(x, w, b)
plt.scatter(x, y, color="blue", label="Actual Points")
plt.plot(x, y_pred, color="red", label="Fitted Line")
plt.xlabel("X (Input)")
plt.ylabel("y (Output)")
plt.title("Linear Regression From Scratch")
plt.legend()
plt.show()

# plot cost over iteration
plt.plot(cost_history, color="green")
plt.title("Cost Function Over Iterations")
plt.xlabel("Iteration")
plt.ylabel("Cost")
plt.show()



 







    






        






        



