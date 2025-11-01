import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

vector = np.random.rand(5,3)
classes = np.random.randint(0,2,5)

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

# Give each vector a different starting point
for i, (vec, cls) in enumerate(zip(vector, classes)):
    ax.quiver(i, i, 0, vec[0], vec[1], vec[2], color=("r" if cls == 1 else "b"), length=1)

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
plt.show()
