import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator
import torch

state = torch.load("outputs/iris.pt")
x = np.array([-1.2420, -0.1104, -1.3248, -1.1883], dtype=np.float32) 
y_expected_logits = np.array([22.321669, 10.049037, -27.516743], dtype=np.float32)

W1 = state["0.weight"].numpy()
W2 = state["2.weight"].numpy()
W3 = state["4.weight"].numpy()

b1 = state["0.bias"].numpy()
b2 = state["2.bias"].numpy()
b3 = state["4.bias"].numpy()

x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, x.shape)
y_info = helper.make_tensor_value_info(
    "y",
    TensorProto.FLOAT,
    y_expected_logits.shape
)

nodes = [
    helper.make_node("Gemm", ["x", "W1", "b1"], ["z1"], transB=1),
    helper.make_node("Relu", ["z1"], ["h1"]),
    helper.make_node("Gemm", ["h1", "W2", "b2"], ["z2"], transB=1), 
    helper.make_node(
        "Gemm", ["z2", "W3", "b3"], ["y"], transB=1
    ), 
]

graph = helper.make_graph(
    nodes,
    "tiny",
    [x_info],
    [y_info],
    initializer=[
        numpy_helper.from_array(W1, "W1"),
        numpy_helper.from_array(b1, "b1"),
        numpy_helper.from_array(W2, "W2"),
        numpy_helper.from_array(b2, "b2"),
        numpy_helper.from_array(W3, "W3"),
        numpy_helper.from_array(b3, "b3"),
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])


onnx.checker.check_model(model)  # fun fact, that python onnx have such thing
onnx.save(model, "tiny.onnx")
print(onnx.printer.to_text(model))

