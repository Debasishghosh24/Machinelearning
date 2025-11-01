
import numpy as np


array = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
print("Array : " + str(array))
n = array.size

N = 4
M = n//N

reshaped1 = array.reshape((N, M))


print("First Reshaped Array : ")
print(reshaped1)


reshaped2 = np.reshape(array, (2, 8))


print("Second Reshaped Array : ")
print(reshaped2)