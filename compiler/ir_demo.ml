(* Demonstrates the IR: the Iris network built by hand, then printed and inspected.
   Usage: dune exec ./ir_demo.exe 
   *)

open Ir_types
open Ir_impl

(* --- Operator definitions ------------------------------------------------------ *)

(* Two rows of an operator table, copied from onnx.defs.get_schema(name, 20).
   param_types keeps only the element types Ir knows. *)
let gemm : operator =
  {
    key = { domain = ""; op_type = "Gemm"; since_version = 13 };
    inputs =
      [
        { name = "A"; presence = Single; param_types = [ Float32; Int32 ] };
        { name = "B"; presence = Single; param_types = [ Float32; Int32 ] };
        { name = "C"; presence = Optional; param_types = [ Float32; Int32 ] };
      ];
    outputs = [ { name = "Y"; presence = Single; param_types = [ Float32; Int32 ] } ];
    attributes =
      [
        { name = "alpha"; kind = Float_kind; default = Some (Float 1.0) };
        { name = "beta"; kind = Float_kind; default = Some (Float 1.0) };
        { name = "transA"; kind = Int_kind; default = Some (Int 0) };
        { name = "transB"; kind = Int_kind; default = Some (Int 0) };
      ];
  }

let relu : operator =
  {
    key = { domain = ""; op_type = "Relu"; since_version = 14 };
    inputs = [ { name = "X"; presence = Single; param_types = [ Float32; Int8; Int16; Int32 ] } ];
    outputs = [ { name = "Y"; presence = Single; param_types = [ Float32; Int8; Int16; Int32 ] } ];
    attributes = [];
  }

(* --- Building the graph -------------------------------------------------------- *)

let element_count shape = List.fold_left ( * ) 1 shape

(* Fake weights: the demo is about structure, not about the trained numbers. *)
let constant name shape =
  make_tensor ~name ~shape (In_model (Array.make (element_count shape) 0.0))

let computed name shape = make_tensor ~name ~shape Computed_by_node

(* nn.Linear stores its weight as [out; in], hence transB = 1. *)
let linear_attributes =
  [ ("alpha", Float 1.0); ("beta", Float 1.0); ("transA", Int 0); ("transB", Int 1) ]

let iris : graph =
  (* Each tensor is bound once and then used by name in OCaml, so the node that
     produces it and the node that reads it share the very same value. *)
  let measurements = make_tensor ~name:"measurements" ~shape:[ 1; 4 ] By_user in
  let linear = computed "linear" [ 1; 16 ] in
  let relu_out = computed "relu" [ 1; 16 ] in
  let linear_1 = computed "linear_1" [ 1; 8 ] in
  let scores = computed "scores" [ 1; 3 ] in
  let linear_layer name input weight bias output =
    make_node ~name ~inputs:[ input; weight; bias ] ~outputs:[ output ]
      ~attributes:linear_attributes gemm
  in
  {
    inputs = [ measurements ];
    outputs = [ scores ];
    nodes =
      [
        linear_layer "node_linear" measurements (constant "0.weight" [ 16; 4 ])
          (constant "0.bias" [ 16 ]) linear;
        make_node ~name:"node_relu" ~inputs:[ linear ] ~outputs:[ relu_out ] relu;
        linear_layer "node_linear_1" relu_out (constant "2.weight" [ 8; 16 ])
          (constant "2.bias" [ 8 ]) linear_1;
        linear_layer "node_linear_2" linear_1 (constant "4.weight" [ 3; 8 ])
          (constant "4.bias" [ 3 ]) scores;
      ];
  }

(* --- Printing ------------------------------------------------------------------ *)

let string_of_shape shape =
  "[" ^ String.concat "; " (List.map string_of_int shape) ^ "]"

let string_of_element = function
  | Float32 -> "float32"
  | Int8 -> "int8"
  | Int16 -> "int16"
  | Int32 -> "int32"

let string_of_tensor (tensor : tensor) =
  Printf.sprintf "%s : %s%s" tensor.name
    (string_of_element tensor.element_type)
    (string_of_shape tensor.shape)

let string_of_attribute = function
  | Float value -> Printf.sprintf "%g" value
  | Int value -> string_of_int value
  | Floats values -> "[" ^ String.concat "; " (List.map (Printf.sprintf "%g") values) ^ "]"
  | Ints values -> string_of_shape values
  | String value -> Printf.sprintf "%S" value

let string_of_call (node : node) =
  let attributes =
    match node.attributes with
    | [] -> ""
    | attributes ->
        "<"
        ^ String.concat ", "
            (List.map (fun (name, value) -> name ^ "=" ^ string_of_attribute value) attributes)
        ^ ">"
  in
  node.operator.key.op_type ^ attributes

(* The graph as a chain of let-bindings: one line per node. *)
let print_graph (graph : graph) =
  let names tensors = String.concat ", " (List.map (fun (t : tensor) -> t.name) tensors) in
  Printf.printf "graph (%s) -> (%s)\n"
    (String.concat ", " (List.map string_of_tensor graph.inputs))
    (String.concat ", " (List.map string_of_tensor graph.outputs));
  List.iter
    (fun (node : node) ->
      Printf.printf "  let %s = %s(%s)\n"
        (String.concat ", " (List.map string_of_tensor node.outputs))
        (string_of_call node) (names node.inputs))
    graph.nodes

(* --- Inspecting ---------------------------------------------------------------- *)

let constants (graph : graph) =
  List.concat_map
    (fun (node : node) ->
      List.filter
        (fun (tensor : tensor) ->
          match tensor.source with In_model _ -> true | By_user | Computed_by_node -> false)
        node.inputs)
    graph.nodes

(* The number of inputs an operator accepts follows from its parameters:
   Optional may be left out, Variadic can repeat without limit. *)
let input_count (operator : operator) =
  let required =
    List.length (List.filter (fun (p : parameter) -> p.presence <> Optional) operator.inputs)
  in
  let variadic = List.exists (fun (p : parameter) -> p.presence = Variadic) operator.inputs in
  let maximum = if variadic then "unbounded" else string_of_int (List.length operator.inputs) in
  Printf.sprintf "%d to %s" required maximum

let () =
  print_endline "1. The graph, printed as let-bindings:";
  print_graph iris;

  print_endline "\n2. Constants (the tensors whose source is In_model):";
  let weights = constants iris in
  List.iter (fun tensor -> print_endline ("  " ^ string_of_tensor tensor)) weights;
  Printf.printf "  %d numbers in total\n"
    (List.fold_left (fun total (t : tensor) -> total + element_count t.shape) 0 weights);

  print_endline "\n3. Sharing: the output of node 1 is the input of node 2.";
  let first, second, third =
    match iris.nodes with
    | first :: second :: third :: _ -> (first, second, third)
    | _ -> assert false
  in
  Printf.printf "  same tensor (==): %b\n" (List.hd first.outputs == List.hd second.inputs);

  print_endline "\n4. All Gemm nodes point to the same operator definition, not to copies.";
  Printf.printf "  node_linear.operator == node_linear_1.operator: %b\n"
    (first.operator == third.operator);

  print_endline "\n5. Number of inputs, derived from the definitions:";
  List.iter
    (fun (operator : operator) ->
      Printf.printf "  %s accepts %s inputs\n" operator.key.op_type (input_count operator))
    [ gemm; relu ];

  print_endline "\n6. Structural (=) versus physical (==) equality:";
  let a = computed "linear" [ 1; 16 ] and b = computed "linear" [ 1; 16 ] in
  Printf.printf "  two separately built tensors with equal fields: a = b is %b, a == b is %b\n"
    (a = b) (a == b)
