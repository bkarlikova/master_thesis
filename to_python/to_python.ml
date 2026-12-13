open Ir

(* ONNX names like "0.weight" are not valid Python names, and a name like "relu" would hide the
   relu helper, so every tensor name gets the prefix "t_" and its other characters become "_". *)
let python_name (name : string) : string =
  let valid c = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') in
  "t_" ^ String.map (fun c -> if valid c then c else '_') name

let codegen (node: node) =
  let output = python_name node.output in
  match node.operator, List.map python_name node.input with
  | Gemm { transB = true; _ }, [a; b; c] -> output  ^ " = add(multiply(" ^ a ^ ", transpose(" ^ b ^ ")), " ^ c ^ ")"
  | Gemm { transB = false; _ }, [a; b; c] -> output  ^ " = add(multiply(" ^ a ^ ", " ^ b ^ "), " ^ c ^ ")"
  | Relu, [a] -> output  ^ " = " ^ "relu(" ^ a ^ ")"
  | _ -> failwith ("invalid node")

let rec python_list dims values =
  match dims with
  | [] -> (
      match values with
      | [ value ] -> Printf.sprintf "%.17g" value
      | _ -> failwith "python_list: a scalar needs exactly one value")
  | size :: rest ->
      let block = List.fold_left ( * ) 1 rest in
      let element index = python_list rest (List.take block (List.drop (index * block) values)) in
      "[" ^ String.concat ", " (List.init size element) ^ "]"

let codegen_weight (t : tensor) =
  match t.kind with
  | Weight values ->
      if List.length values <> List.fold_left ( * ) 1 t.dim then
        failwith ("codegen_weight: " ^ t.name ^ " has the wrong number of values for its dim");
      python_name t.name ^ " = " ^ python_list t.dim values
  | Input -> failwith ("codegen_weight: " ^ t.name ^ " has no values at compile time")

let helpers_file = "helpers.py"

let read_helpers () =
  match In_channel.with_open_text helpers_file In_channel.input_all with
  | text -> text
  | exception Sys_error message ->
      failwith ("cannot read " ^ helpers_file ^ " (run from to_python/): " ^ message)

let indent line = "    " ^ line

(* The __main__ block reads the input values from the command line, so the generated file can be
   run on any flower: python3 iris_generated.py -1.2420 -0.1104 -1.3248 -1.1883 *)
let main_lines (model : model) =
  [
    "import sys";
    "if __name__ == \"__main__\":";
    indent (Printf.sprintf "%s = [[float(value) for value in sys.argv[1:]]]" (python_name model.x.name));
    indent (Printf.sprintf "scores = model(%s)" (python_name model.x.name));
    indent "print(\"scores:\", scores)";
    indent "print(\"predicted class:\", argmax(scores))";
  ]

let python_program (model : model) =
  let lines =
    [ read_helpers () ]
    @ List.map codegen_weight model.weights
    @ [ ""; ""; Printf.sprintf "def model(%s):" (python_name model.x.name) ]
    @ List.map (fun (n : node) -> indent (codegen n)) model.nodes
    @ [ indent (Printf.sprintf "return %s[0]" (python_name model.output)); ""; "" ]
    @ main_lines model
  in
  String.concat "\n" lines ^ "\n"


let file = "../models/outputs/iris.onnx"

let load_model path : Onnx.Onnx.ModelProto.t =
  match In_channel.with_open_bin path In_channel.input_all with
  | exception Sys_error message -> failwith message
  | bytes -> (
      match Onnx.Onnx.ModelProto.from_proto (Ocaml_protoc_plugin.Reader.create bytes) with
      | Ok model -> model
      | Error error -> failwith ("invalid model: " ^ Ocaml_protoc_plugin.Result.show_error error))

let () =
  let output_file = if Array.length Sys.argv > 1 then Sys.argv.(1) else "iris_generated.py" in
  let program = python_program (Convert.convert (load_model file)) in
  Out_channel.with_open_text output_file (fun channel -> Out_channel.output_string channel program);
  Printf.printf "wrote %s\n" output_file
