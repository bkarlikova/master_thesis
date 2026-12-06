import numpy as np
import torch

state = torch.load("outputs/iris.pt")
for name, tensor in state.items():
    print(name, tuple(tensor.shape))


x = np.array([-1.2420, -0.1104, -1.3248, -1.1883], dtype=np.float32) # tensor by user
y_true = 0

# tensors by model 
W1 = state["0.weight"].numpy()
W2 = state["2.weight"].numpy()
W3 = state["4.weight"].numpy()

b1 = state["0.bias"].numpy()
b2 = state["2.bias"].numpy()
b3 = state["4.bias"].numpy()

print("------------------------------------------------------")
z1 = W1 @ x + b1
print("1st hidden layer before relu:\n", z1.shape, z1)
h1 = np.maximum(z1, 0)  # relu -> all negative numbers are 0, positive the same
print("------------------------------------------------------")
print("1st hidden layer:\n", h1.shape, h1)

z2 = W2 @ h1 + b2
h2 = np.maximum(z2, 0)
print("------------------------------------------------------")
print("2nd hidden layer:\n", h2.shape, h2)

y =  W3 @ h2 + b3
print("------------------------------------------------------")
print("Y tensor:", y.shape, y)
print("------------------------------------------------------")
predicted = y.argmax() 
print(f"Predicted: {predicted}, True: {y_true}")