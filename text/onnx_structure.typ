#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

// ONNX graph diagrams, styled after the graphs in the ONNX documentation:
// graph inputs/outputs and intermediate tensors are ellipses, initializers
// (weights) are grey ellipses, operators are boxes.

#let onnx-colors = (
  io: rgb("#dbe9f6"),
  init: rgb("#e6e6e6"),
  op: rgb("#fdf1d6"),
  stroke: luma(40%),
)

// A graph input or output.
#let tensor(pos, name, shape: none, label: none) = node(
  pos,
  {
    raw(name)
    if shape != none { linebreak(); text(size: 0.8em, raw(shape)) }
  },
  name: label,
  shape: fletcher.shapes.ellipse,
  fill: onnx-colors.io,
  stroke: onnx-colors.stroke,
)

// An initializer: a constant tensor stored in the model (weights, biases).
#let initializer(pos, name, shape: none, label: none) = node(
  pos,
  {
    raw(name)
    if shape != none { linebreak(); text(size: 0.8em, raw(shape)) }
  },
  name: label,
  shape: fletcher.shapes.ellipse,
  fill: onnx-colors.init,
  stroke: (paint: onnx-colors.stroke, dash: "dashed"),
)

// An operator node. `attrs` is a dictionary of ONNX attributes, shown below the op type.
#let op(pos, op-type, attrs: (:), label: none) = node(
  pos,
  {
    strong(op-type)
    for (key, value) in attrs {
      linebreak()
      text(size: 0.8em, raw(key + "=" + str(value)))
    }
  },
  name: label,
  corner-radius: 3pt,
  fill: onnx-colors.op,
  stroke: onnx-colors.stroke,
)

// A data-flow edge. `name` is the tensor name carried along the edge.
#let flow(from, to, name: none) = edge(
  from,
  to,
  "-|>",
  if name != none { text(size: 0.8em, raw(name)) },
  label-side: center,
  label-fill: white,
)

#let onnx-graph(..body) = diagram(
  spacing: (12mm, 9mm),
  node-inset: 6pt,
  ..body,
)

// ---------------------------------------------------------------------------

= ONNX model structure <onnx-structure>

1. declare a model in python 
2. translating to .onnx file using `torch.onnx.export()` (note: this fuction already perform set of optimization so the model is not one to one)
3. loading `.onnx` file to OCaml using `ocaml-protoc-plugin` (https://github.com/andersfugmann/ocaml-protoc-plugin)
4. transforming loaded model into OCaml types
5. perform optimizations/checks/...
6. translating to WASM



