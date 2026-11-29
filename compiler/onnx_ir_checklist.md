# ONNX IR spec checklist

Source: [`docs/IR.md`](https://github.com/onnx/onnx/blob/v1.23.2/docs/IR.md) at onnx v1.23.2
(the version our `onnx.proto` comes from). Section names are IR.md's headings.

Each item has:

- **What:** what the thing is, with an example from `iris.onnx` or `iris_knn.onnx` where possible.
- **Spec:** what IR.md requires (MUST / SHOULD / MAY as in RFC 2119).
- **Now:** how the current `ir.ml` handles it (updated after the switch to operator definitions,
  2026-11-29). `convert` doesn't exist yet, so nothing is checked yet.
- **Suggestion:** a recommendation for the current plan (small neural networks, inference,
  float32, static shapes, batch fixed at compile time); the decision is yours.
  - *essential*: needed for correct results. *Represent* means in `ir.ml`; *check* means in
    `convert`, rejecting the model if violated.
  - *essential soon*: cheap and common in real models.
  - *reject*: not supported; `convert` stops with a clear error.
  - *ignore*: allowed only when the item can't change the result.
  - *keep for error messages*: no effect on the result, but makes errors readable.
  - *depends on target set*: decide once the set of target models is chosen.

  The rule behind it: ignoring something that changes the meaning gives silently wrong
  output, so everything unsupported that isn't harmless is rejected.

To see the examples yourself: `protoc --decode=onnx.ModelProto onnx.proto < ../models/outputs/iris.onnx`.

---

## Models

The model is the outer wrapper (`ModelProto`): metadata plus exactly one main graph.

### M1. `ir_version`

- **What:** the version of the *file format* (this spec), not of the model or the operators.
  It tells a reader which fields can appear. `iris.onnx` has `ir_version: 10`.
- **Spec:** the ONNX version assumed by the model; valid values are listed in `onnx.proto`.
- **Now:** not represented.
- **Suggestion:** **ignore**: describes the file format, not the computation. At most reject versions older than you've tested.

### M2. `opset_import`

- **What:** a list of (domain, version) pairs saying which operator sets the model uses and in
  which version. Operators change between versions: e.g. Softmax's meaning changed in opset 13,
  and Gemm's bias `C` became optional in opset 11. So `Gemm` alone isn't enough to know what a
  node computes; you need `Gemm` + its opset version. `iris.onnx` imports `("", 20)`;
  `iris_knn.onnx` imports `("", 22)` and `("ai.onnx.ml", 1)`.
- **Spec:** an implementation "must support all operators in the set or reject the model".
- **Now:** `operator_key` has `since_version`, so each operator definition belongs to an opset version. The model's `opset_import` isn't read yet, and choosing the right definition (the largest `since_version` ≤ the model's opset) is for `convert`.
- **Suggestion:** **essential (check)**: accept only the opset versions whose operator semantics you've checked; reject the rest. IR.md requires "support … or reject".

### M3. Domain (and the default domain)

- **What:** a namespace for operators, like a module or package name. The same `op_type` can
  exist in two domains with different meanings. Three official domains:
  `ai.onnx` (neural network operators: Gemm, Relu, Conv, …), `ai.onnx.ml` (classic ML: Scaler,
  ZipMap, TreeEnsemble, …) and `ai.onnx.preview.training`. Anyone can define their own,
  e.g. `com.microsoft` for ONNX Runtime's extra operators. Domains appear in two places:
  in `opset_import` (which sets are used) and on every node (which set this node's operator is from).
- **Spec:** every model implicitly imports the default operator set. `onnx.proto` adds that
  `""` and `"ai.onnx"` both name it. All `iris.onnx` nodes have no domain, i.e. the default.
- **Now:** `operator_key` has `domain`, so a `Relu` from another domain is a different definition. Not checked yet.
- **Suggestion:** **essential (check)**: accept only the default domain (`""` / `ai.onnx`); otherwise a node called Relu might not be ONNX's Relu.

### M4. `ai.onnx.ml` (the ONNX-ML variant)

- **What:** the classic-ML operator set. `iris_knn.onnx` uses 4 of its operators:
  `Scaler`, `ArrayFeatureExtractor` (×2) and `ZipMap`. The other 21 nodes are default-domain.
- **Spec:** ONNX-ML extends ONNX with "ML algorithms that are not based on neural networks".
- **Now:** not represented.
- **Suggestion:** **reject**: not neural networks. `iris_knn.onnx` is the test that rejection works.

### M5. `functions` (model-local functions)

- **What:** a model can define its own operator as a small graph of other operators (like a
  macro or helper function) and nodes can call it. A runtime may inline the body or use its own
  implementation.
- **Spec:** functions are identified by (name, domain) and, from IR 10, `overload`.
- **Now:** not represented.
- **Suggestion:** **reject**: unless your target models contain functions (check them). Inlining could come later.

### M6. `training_info`

- **What:** extra graphs for training (initialization step, training step) and which initializers
  are trainable state. Only training models have it.
- **Spec:** an inference-only runtime may ignore it.
- **Now:** not represented.
- **Suggestion:** **ignore**: inference only; IR.md says an inference runtime may ignore it.

### M7. Model semantics

- **What:** what a model *means* mathematically. An inference model is a pure function
  `inputs → outputs`: no hidden state, no side effects. (This is the sentence to cite when you
  say a compiled model computes a function.)
- **Spec:** same input → same output, except for random-number operators.
- **Now:** matches: a `graph` has no state.
- **Suggestion:** **essential (cite)**: nothing to implement; it's the definition of what the compiled module must compute.

---

## Graphs

The graph (`GraphProto`) is the computation itself: inputs, outputs, constants and nodes.

### G1. Graph `name`

- **What:** a label for the graph. `iris.onnx`'s is `main_graph`; `iris_knn.onnx`'s is `ONNX(Pipeline)`.
  It matters more for subgraphs and error messages than for the main graph.
- **Spec:** MUST be specified.
- **Now:** not represented.
- **Suggestion:** **ignore**: doesn't affect the result.

### G2. `node` list: topological order, no cycles

- **What:** topological order means every node comes after the nodes that produce its inputs,
  so you can execute the list top to bottom. No cycles means the graph is a DAG (loops exist
  only inside `Loop`/`Scan` subgraphs, never as edges).
- **Spec:** MUST be topologically sorted and acyclic.
- **Now:** `nodes : node list`; order kept, not checked.
- **Suggestion:** **essential (check)**: code generation emits nodes in list order. Check it, or sort the nodes yourself.

### G3. Graph `input`

- **What:** the values the caller provides, with name, element type and shape.
  `iris.onnx`: `measurements : float32[1, 4]`.
- **Spec:** the main graph's inputs MUST have a name, type and a shape (at least the rank, i.e.
  the number of dimensions; the sizes themselves may be unknown).
- **Now:** `inputs : tensor list`.
- **Suggestion:** **essential (represent)**: becomes the WASM input interface.

### G4. Graph `output`

- **What:** the values the caller gets back. `iris.onnx`: `scores : float32[1, 3]`.
- **Spec:** same rules as inputs. Execution is complete once all outputs are written.
- **Now:** `outputs : tensor list`.
- **Suggestion:** **essential (represent)**: becomes the WASM output interface.

### G5. `initializer` as a constant

- **What:** a named tensor whose values are stored in the file: the trained weights and biases.
  `iris.onnx` has six: `0.weight [16, 4]`, `0.bias [16]`, … `4.bias [3]`. The names come from
  PyTorch's `nn.Sequential` positions (layer 0, 2, 4).
- **Spec:** an initializer whose name is *not* a graph input is a constant.
- **Now:** `source = In_model data`.
- **Suggestion:** **essential (represent)**: the weights.

### G6. `initializer` that is also a graph input

- **What:** if a name is both a graph input and an initializer, the stored values are only a
  *default*: the caller may pass their own values instead. Older exporters did this for all weights.
- **Spec:** a runtime MAY let the caller override the value, and MAY let them omit it.
  Constants not meant to be overridden SHOULD appear only as initializers.
- **Now:** no case for it: a tensor is either `By_user` or `In_model`.
- **Suggestion:** **reject, or treat as constant**: either is fine, but write down which one.

### G7. `value_info`

- **What:** optional type and shape annotations for values that are *not* graph inputs or outputs.
  Exporters or shape inference fill it in. `iris.onnx` has entries for the weights and for
  `linear`, `relu`, `linear_1` (e.g. `relu : float32[1, 16]`).
- **Spec:** optional; used to store type and shape information.
- **Now:** every tensor has a shape, but where `convert` gets intermediate shapes from
  (`value_info`, or computing them per operator) isn't decided.
- **Suggestion:** **optional**: shapes can come from here or be computed per operator; useful as a cross-check.

### G8. SSA: unique output names

- **What:** single static assignment: every value is assigned exactly once, so a name always
  means one value. Same idea as your let-binding printout: each `let` introduces a new name.
- **Spec:** all node output names MUST be unique within a graph.
- **Now:** not checked.
- **Suggestion:** **essential (check)**: the memory plan gives each value one buffer, so each name may be written once.

### G9. Unique definition

- **What:** a value is *defined* by being a graph input, an initializer or a node output, and
  *used* as a node input or graph output. Each name must have one definition.
- **Spec:** MUST be unique, except a name may be both a graph input and an initializer (G6).
- **Now:** not checked.
- **Suggestion:** **essential (check)**: same reason as G8.

### G10. Every node input resolves

- **What:** every name a node reads must be defined somewhere (G9). In the file this is just
  strings, so a typo or a missing initializer gives a dangling reference.
- **Spec:** a node input refers to a graph input, an initializer or a node output.
- **Now:** true by construction for hand-built graphs (you pass the tensor, not its name);
  `convert` will have to resolve names and report the ones it can't.
- **Suggestion:** **essential (check)**: a dangling name must be an error in `convert`, not a crash later.

### G11. Graph output produced by a node

- **What:** a graph output isn't a separate value: it *is* the node output with the same name.
  In `iris.onnx`, the last Gemm writes `scores`, and `scores` is the graph output.
- **Spec:** when a node output's name equals a graph output's name, that node computes it.
- **Now:** holds when both lists contain the same OCaml tensor.
- **Suggestion:** **essential (represent)**: holds automatically if graph outputs are the same tensors the nodes produce.

### G12. Graph output that is an input or a constant

- **What:** by the rules above, a graph output could also be a graph input (passed straight
  through) or an initializer, with no node computing it. Rare, but valid.
- **Spec:** allowed (follows from G9–G11).
- **Now:** not considered.
- **Suggestion:** **reject for now**: rare; supporting it means copying an input or constant to the output.

---

## Names

### N1. Namespaces

- **What:** different kinds of names live in separate namespaces, so a node and a tensor may
  have the same name without a clash. IR.md lists six: Value (tensors), Node, Graph,
  Attribute, Operator and Shape (dimension variables, see T7).
- **Spec:** within one namespace, names MUST be unique per graph.
- **Now:** tensor `name` and node `name` are separate fields.
- **Suggestion:** **essential (represent)**: already done by keeping tensor and node names apart.

### N2. C90 identifier syntax

- **What:** a C identifier: letters, digits and `_`, not starting with a digit. Useful if names
  become identifiers in generated code.
- **Spec:** names SHOULD follow it (a recommendation, not a requirement).
  PyTorch's `0.weight` already breaks it (starts with a digit, contains `.`).
- **Now:** not checked.
- **Suggestion:** **ignore**: a SHOULD that PyTorch already breaks. Sanitize only if names end up in generated code.

### N3. Node name

- **What:** a label for a node, for error messages and debugging. `iris.onnx`'s nodes are
  `node_linear`, `node_relu`, `node_linear_1`, `node_linear_2`.
- **Spec:** optional, "used for diagnostic purposes only".
- **Now:** `name : string` (required).
- **Suggestion:** **keep for error messages**: doesn't affect the result, but makes errors readable.

---

## Nodes

A node (`NodeProto`) is one call of an operator: which operator, which values go in and out,
and the attributes.

### D1. `op_type` + `domain`

- **What:** together they name the operator a node calls, e.g. `("", "Gemm")` or
  `("ai.onnx.ml", "Scaler")`. Plus the domain's version from `opset_import` (M2), this fixes
  the operator's exact meaning.
- **Spec:** the operator MUST be declared by one of the imported operator sets.
- **Now:** `node.operator : operator` holds the operator definition itself; its `key` has `domain`, `op_type` and `since_version`.
- **Suggestion:** **essential (represent)**: the operator; combined with M2 and M3 for its exact meaning.

### D2. Inputs and outputs are positional

- **What:** a node's inputs match the operator's parameters by position, not by name. For Gemm:
  1st = A, 2nd = B, 3rd = C. Attributes, by contrast, are matched by name (`alpha`, `transB`).
- **Spec:** inputs and outputs are "positionally associated" with the operator's.
- **Now:** `inputs : tensor list`, order kept; the definition's `inputs : parameter list` gives each position a name (`A`, `B`, `C`).
- **Suggestion:** **essential (represent)**: input order is meaning (A, B, C for Gemm).

### D3. Signature: arity, types, attributes

- **What:** the operator spec says how many inputs and outputs a node needs (arity), which
  element types are allowed (the type variable `T`) and which attributes exist. E.g. Relu takes
  exactly one input; Gemm takes 2 or 3.
- **Spec:** a node MUST satisfy its operator's signature.
- **Now:** described: each `parameter` has a `presence` and `param_types`, each `attribute_spec` a `kind`. Not checked yet: that's `convert`'s job. Not expressible yet: "A, B and C share the same type T".
- **Suggestion:** **essential (check)**: arity, element types and attributes per operator.

### D4. Variadic inputs and outputs

- **What:** the last parameter may accept any number of values, e.g. `Max(x1, …, xn)`, `Sum`,
  `Concat`. `iris_knn.onnx` uses `Concat`.
- **Spec:** at least the minimum arity must be given.
- **Now:** represented: `presence = Variadic`. No variadic operator is defined yet.
- **Suggestion:** **depends on target set**: only if your models use `Concat`, `Sum`, `Max`, … Otherwise nothing to do.
- **Decision:** support (chosen 2026-11-29).

### D5. Optional inputs left out at the end

- **What:** some inputs may be omitted, and trailing ones can simply be left off. A Gemm with
  only `A` and `B` (no bias `C`) is valid since opset 11.
- **Spec:** a node MAY forgo optional inputs; an operator MAY skip computing unrequested optional outputs.
- **Now:** represented: `presence = Optional`. `ir_demo.ml`'s Gemm definition has `C` optional, so it accepts 2 to 3 inputs.
- **Suggestion:** **essential soon (support)**: Gemm without a bias is valid and some exporters produce it.
- **Decision:** support (chosen 2026-11-29).

### D6. Optional inputs left out in the middle

- **What:** to skip an optional input that has later inputs after it, the name is the empty
  string `""`. E.g. `Clip(x, "", max)` sets only a maximum. So `""` is not a tensor name.
- **Spec:** an empty name means "not provided".
- **Now:** not represented.
- **Suggestion:** **reject (explicitly)**: so `""` is never looked up as a tensor name.

### D7. Dynamic-optional values (IR ≥ 8)

- **What:** a separate *type* `optional(T)`: a value that may be present or absent at run time,
  like OCaml's `'a option`. Converted with the `Optional` and `OptionalGetElement` operators.
- **Spec:** a distinct type from the plain tensor type.
- **Now:** not represented.
- **Suggestion:** **reject**: not used by plain feed-forward networks.

### D8. Node `overload` (IR ≥ 10)

- **What:** when a model has several functions (M5) with the same name, this picks which one a
  node calls.
- **Spec:** part of a function's unique id.
- **Now:** not represented.
- **Suggestion:** **reject**: goes with functions (M5).

---

## Attributes

### A1. Attributes are compile-time constants

- **What:** the two ways to give an operator information: *inputs* are values that flow through
  the graph; *attributes* are fixed when the model is built. Gemm's `alpha`, `beta`, `transA`,
  `transB` are attributes; its A, B, C are inputs. (Weights are inputs that happen to be constant.)
- **Spec:** attribute values are runtime constants, not computed at run time.
- **Now:** matches: values live in `node.attributes : (string * attribute) list`, descriptions in `operator.attributes : attribute_spec list`.
- **Suggestion:** **essential (represent)**: already done: attributes live in the `operator` constructors.

### A2. Attribute value kinds

- **What:** an attribute holds one of: float `f`, int `i`, string `s`, tensor `t`, graph `g`,
  or a list of one of those. `iris.onnx`'s Gemm has `alpha: f = 1`, `transB: i = 1`
  (there is no bool kind; booleans are ints 0/1).
- **Spec:** an attribute MUST have exactly one value field set.
- **Now:** `attribute` values `Float | Int | Floats | Ints | String`, with a matching `attribute_kind`. No tensor or graph kind; no `Bool` (booleans are `Int 0/1`, as in ONNX).
- **Suggestion:** **essential (check)**: check each attribute has the kind you expect (e.g. `alpha` is a float).

### A3. Missing attribute → default

- **What:** the file may leave attributes out; their values then come from the operator spec,
  e.g. Gemm's `alpha` defaults to 1.0. PyTorch writes all four Gemm attributes; other exporters
  often omit them.
- **Spec:** defaults are defined per operator in `Operators.md`.
- **Now:** `attribute_spec.default : attribute option` (`None` = required). `convert` must fill in the defaults so node attributes are complete.
- **Suggestion:** **essential (check)**: fill in the spec's defaults in `convert`.

### A4. Unknown attribute

- **What:** an attribute name the operator doesn't have, e.g. a typo `transb`.
- **Spec:** not allowed (it violates the signature, D3).
- **Now:** detectable (an unknown name has no `attribute_spec`), not checked yet.
- **Suggestion:** **essential (check)**: reject; ignoring an unknown attribute can silently change the meaning.

### A5. Graph attributes (subgraphs)

- **What:** control-flow operators take whole graphs as attributes: `If` (then/else branches),
  `Loop` and `Scan` (loop bodies). `iris_knn.onnx` has a `Scan` whose body computes the
  distances to the training flowers. A subgraph may read names from the outer graph, but may
  not redefine (shadow) them.
- **Spec:** see G-rules; subgraphs MUST name their inputs and outputs.
- **Now:** not represented.
- **Suggestion:** **reject**: control flow; kNN's `Scan` is the rejection test.

### A6. `ref_attr_name`

- **What:** inside a function body (M5), an attribute can say "use the caller's attribute X"
  instead of holding a value, like a parameter.
- **Spec:** only allowed inside function bodies.
- **Now:** not represented.
- **Suggestion:** **reject**: only exists inside functions (M5).

---

## External tensor data

### E1. Weights in a separate file

- **What:** protobuf files are limited to 2 GB, so large models store initializer data in a
  separate file (`model.onnx.data`), giving the file name, offset and length. `iris.onnx` was
  exported with `external_data=False`, so everything is inside it.
- **Spec:** the path is relative to the model file; when used, the tensor MUST NOT also have inline data.
- **Now:** `load.ml` reads only the `.onnx` file.
- **Suggestion:** **essential soon (support)**: PyTorch writes a separate `.onnx.data` file unless told not to (`iris.py` passes `external_data=False`).

### E2. Path safety (not in IR.md)

- **What:** the external path comes from the file, so it could be `../../somewhere/else`.
  A compiler that reads it blindly reads files outside the model's folder.
- **Spec:** not covered by IR.md.
- **Now:** not considered.
- **Suggestion:** **essential (check), once E1 is supported**: keep the path inside the model's folder.

---

## Tensors and types

### T1. Tensor = (values, shape)

- **What:** IR.md's mathematical definition: a tensor is a pair (V, S) of a value list and a
  shape, with `length V = product of S`. `0.weight` has S = [16, 4], so V has 64 values.
- **Spec:** the lengths MUST agree.
- **Now:** holds for `In_model` only if the tensor was built correctly; not checked.
- **Suggestion:** **essential (check)**: the weights must fit the memory planned for them.

### T2. Scalars

- **What:** a scalar has shape `[]` (rank 0) and one value. It is *not* the same as a vector of
  length 1, shape `[1]`, even though both hold one number.
- **Spec:** "scalars are not vectors of length 1".
- **Now:** `[]` is a valid `shape`.
- **Suggestion:** **essential (represent)**: already works (`[]`); keep `[]` and `[1]` distinct.

### T3. Zero-size dimensions

- **What:** a dimension may be 0, e.g. shape `[0, 5]`: a tensor with no values. Appears e.g. in
  empty batches.
- **Spec:** allowed; then V has length 0.
- **Now:** not considered.
- **Suggestion:** **reject**: not needed for fixed-size inference.

### T4. Element types

- **What:** the type of each number in a tensor. ONNX has many: float16/32/64, bfloat16,
  float8/6/4 variants, int2–int64, uint2–uint64, complex64/128, string, bool. In the file it's an
  integer code (`elem_type: 1` in `iris.onnx` means float32).
- **Spec:** listed in "Tensor Element Types"; the codes are the `DataType` enum in `onnx.proto`.
- **Now:** `Float32 | Int8 | Int16 | Int32`.
- **Suggestion:** **essential (check)**: accept float32, reject the rest for now. More types only if the target set needs them (int8 for quantized models).

### T5. Value types

- **What:** what a graph value can be: a dense tensor (the usual), a sparse tensor, a sequence
  (list of values of one type), a map (key → value table) or an optional (D7). `iris_knn.onnx`'s
  `ZipMap` outputs a sequence of maps: one `{class → probability}` per flower.
- **Spec:** all of these are valid input and output types.
- **Now:** dense tensors only.
- **Suggestion:** **reject**: dense tensors only. kNN's `ZipMap` is the rejection test.

### T6. `dim_value`: fixed dimension

- **What:** a dimension with a known size, e.g. the `4` in `measurements : [1, 4]`.
- **Spec:** an integer (int64).
- **Now:** `shape = int list`.
- **Suggestion:** **essential (represent)**: already done.

### T7. `dim_param`: named dimension

- **What:** a dimension with a name instead of a size, e.g. `["batch", 4]`: "some size, decided
  at run time". The same name means the same size everywhere in the graph. PyTorch exports this
  when you ask for a dynamic batch size.
- **Spec:** dimension variables are not scoped: `"N"` means the same value across the whole model.
- **Now:** not represented.
- **Suggestion:** **essential (check) for graph inputs and outputs**: replace a named batch dimension with the compile-time batch; reject any other name.

### T8. Unknown dimension

- **What:** a dimension with neither a size nor a name: "some size, unrelated to any other".
- **Spec:** valid.
- **Now:** not represented.
- **Suggestion:** **reject**: the WASM interface needs fixed sizes.

### T9. No shape at all

- **What:** a missing shape means even the rank (number of dimensions) is unknown. Different
  from shape `[]`, which means scalar.
- **Spec:** legal for intermediate values, but the main graph's inputs and outputs MUST have a shape.
- **Now:** not represented.
- **Suggestion:** **essential (check) for graph inputs and outputs**: IR.md requires a shape there anyway; reject if missing.

### T10. int64 versus OCaml `int`

- **What:** ONNX stores dimensions and integer attributes as 64-bit integers. OCaml's `int` has
  63 bits, so values above about 4.6 × 10¹⁸ don't fit. Irrelevant for real shapes, but it's a
  difference between spec and IR.
- **Spec:** `int64` everywhere.
- **Now:** OCaml `int`.
- **Suggestion:** **ignore, or a one-line check**: real dimensions never come close to 2⁶²; note it in the thesis.

---

## No effect on the result

IR.md says these are documentation, metadata or hints, so ignoring them doesn't change what the
model computes.

### X1. Producer and model metadata

- **What:** `producer_name` / `producer_version` (which tool wrote the file: `pytorch 2.15.0`,
  `skl2onnx 1.20.0`), `domain` (the model's own namespace) and `model_version`.
- **Spec:** informational.
- **Now:** not represented.
- **Suggestion:** **ignore**: informational.

### X2. `doc_string`

- **What:** human-readable documentation on the model, graph, node, value or attribute.
- **Spec:** SHOULD be present; Markdown allowed.
- **Now:** not represented.
- **Suggestion:** **ignore**: documentation.

### X3. `metadata_props`

- **What:** free key–value pairs. PyTorch puts a lot here: each `iris.onnx` node records the
  PyTorch module it came from and the Python stack trace (`pkg.torch.onnx.stack_trace`).
  Useful for error messages, not for computing.
- **Spec:** on the model, and from IR 10 on graphs, nodes and functions.
- **Now:** not represented.
- **Suggestion:** **keep for error messages**: "node_linear_1 (from torch.nn.Linear) …" beats "node 3 …".

### X4. Multi-device configuration (IR ≥ 11)

- **What:** hints for running one model across several devices (splitting tensors, pipelining).
- **Spec:** "do not affect the computational semantics"; backends MAY ignore them.
- **Now:** not represented.
- **Suggestion:** **ignore**: IR.md says backends may ignore it.

### X5. Operator set documents

- **What:** a file format (`ONNXOPSET`) for describing a whole operator set.
- **Spec:** "no ONNX implementation is known to process" them.
- **Now:** not represented.
- **Suggestion:** **ignore**: no implementation processes them.

---

## Outside IR.md

IR.md leaves these to other documents. They decide operator coverage, the other half of the argument:

- Operator semantics: `docs/Operators.md` (`ai.onnx`) and `docs/Operators-ml.md` (`ai.onnx.ml`).
- External data details: `docs/ExternalData.md`.
- Optional, sequence and map types: `docs/ONNXTypes.md`.
- Shape annotation semantics: `docs/ShapeAnnotationSemantics.md`.
- Versioning rules: `docs/Versioning.md`.
