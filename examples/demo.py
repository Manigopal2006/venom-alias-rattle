import numpy as np
import venom

venom.install()
import vector_add

a = np.array([1, 2, 3], dtype=np.float32)
b = np.array([4, 5, 6], dtype=np.float32)
print(vector_add.vector_add(a, b))
