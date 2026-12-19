import numpy as np
import venom

a = np.array([[1, 2], [3, 4]], dtype=np.float32)
b = np.array([[5, 6], [7, 8]], dtype=np.float32)
print(venom.load("examples/matmul_relu.vm")(a, b))

q = np.array([[1, -2], [3, 4]], dtype=np.int8)
print(venom.load("examples/quantized_matmul.vm")(q, q))
