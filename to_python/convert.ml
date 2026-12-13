open Onnx
open Ir

let floats_of_raw_data (raw : bytes) : float list =
  if Bytes.length raw mod 4 <> 0 then failwith "raw_data length is not a multiple of 4";
  List.init (Bytes.length raw / 4) (fun i -> Int32.float_of_bits (Bytes.get_int32_le raw (i * 4)))

let tensor_of_initializer (t : Onnx.TensorProto.t) : tensor =
  match t.name, t.dims, t.raw_data with
  | Some name, dims, Some values -> { name = name; kind = Weight (floats_of_raw_data values); dim = dims }
  | _ -> failwith "initializer needs a name and raw_data"


let int_of_dimension (d : Onnx.TensorShapeProto.Dimension.t) : int =
  match d.value with
  | `Dim_value n -> n
  | _ -> failwith "only fixed dimensions are supported"

let dims_of_type (t : Onnx.TypeProto.t) : int list =
  match t.value with
  | `Tensor_type { shape = Some shape; _ } -> List.map int_of_dimension shape
  | _ -> failwith "expected a tensor type with a shape"

let tensor_of_input (v : Onnx.ValueInfoProto.t) : tensor =
  match v.name, v.type' with
  | Some name, Some t -> { name; kind = Input; dim = dims_of_type t }
  | _ -> failwith "input needs a name and a type"

let find_attribute (n : Onnx.NodeProto.t) (name : string) : Onnx.AttributeProto.t option =
  List.find_opt (fun (a : Onnx.AttributeProto.t) -> a.name = Some name) n.attribute

let int_attribute (n : Onnx.NodeProto.t) (name : string) (default : int) : int =
  match find_attribute n name with
  | None -> default
  | Some { i = Some value; _ } -> value
  | Some _ -> failwith ("attribute " ^ name ^ " must be an int")

let float_attribute (n : Onnx.NodeProto.t) (name : string) (default : float) : float =
  match find_attribute n name with
  | None -> default
  | Some { f = Some value; _ } -> value
  | Some _ -> failwith ("attribute " ^ name ^ " must be a float")

let operator_of_node (n : Onnx.NodeProto.t) : operator =
  match n.op_type with
  | Some "Gemm" -> 
    if int_attribute n "transA" 0 <> 0 then failwith "Gemm with transA is not supported";
    if float_attribute n "beta" 1.0 <> 1.0 then failwith "Gemm with beta <> 1 is not supported";
    Gemm { transB = int_attribute n "transB" 0 = 1; alpha = float_attribute n "alpha" 1.0 }
  | Some "Relu" -> Relu 
  | Some other -> failwith ("unsupported operator " ^ other)
  | None -> failwith "node without op_type"

let node_of_proto (n : Onnx.NodeProto.t) : node =
  match n.output with
  | [ output ] -> { input = n.input; output; operator = operator_of_node n }
  | _ -> failwith "only nodes with exactly one output are supported"

let convert (m : Onnx.ModelProto.t) : model =
  match m.graph with
  | None -> failwith "model has no graph"
  | Some graph -> (
      match graph.input, graph.output with
      | [ input ], [ { name = Some output; _ } ] ->
          {
            x = tensor_of_input input;
            weights = List.map tensor_of_initializer graph.initializer';
            nodes = List.map node_of_proto graph.node;
            output;
          }
      | _ -> failwith "only models with one input and one named output are supported")