open Ir

let codegen (node: node) = 
  match node.operator, node.input with
  | Gemm { transB = true; _ }, [a; b; c] -> node.output.name  ^ " = add(multiply(" ^ a.name ^ ", transpose(" ^ b.name ^ ")), " ^ c.name ^ ")"
  | Gemm { transB = false; _ }, [a; b; c] -> node.output.name  ^ " = add(multiply(" ^ a.name ^ ", " ^ b.name ^ "), " ^ c.name ^ ")"
  | Relu, [a] -> node.output.name  ^ " = " ^ "relu(" ^ a.name ^ ")"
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
      t.name ^ " = " ^ python_list t.dim values
  | Input | Computed -> failwith ("codegen_weight: " ^ t.name ^ " has no values at compile time")

let helpers_file = "helpers.py"

let read_helpers () =
  match In_channel.with_open_text helpers_file In_channel.input_all with
  | text -> text
  | exception Sys_error message ->
      failwith ("cannot read " ^ helpers_file ^ " (run from to_python/): " ^ message)

let indent line = "    " ^ line

let weight_lines (model : model) =
  List.concat_map
    (fun (n : node) ->
      List.filter_map
        (fun (t : tensor) ->
          match t.kind with
          | Weight _ -> Some (codegen_weight t)
          | Input | Computed -> None)
        n.input)
    model.nodes

(* The __main__ block reads the input values from the command line, so the generated file can be
   run on any flower: python3 iris_generated.py -1.2420 -0.1104 -1.3248 -1.1883 *)
let main_lines (model : model) =
  [
    "import sys";
    "if __name__ == \"__main__\":";
    indent (Printf.sprintf "%s = [[float(value) for value in sys.argv[1:]]]" model.x.name);
    indent (Printf.sprintf "scores = model(%s)" model.x.name);
    indent "print(\"scores:\", scores)";
    indent "print(\"predicted class:\", argmax(scores))";
  ]

let python_program (model : model) =
  let lines =
    [ read_helpers () ]
    @ weight_lines model
    @ [ ""; ""; Printf.sprintf "def model(%s):" model.x.name ]
    @ List.map (fun (n : node) -> indent (codegen n)) model.nodes
    @ [ indent (Printf.sprintf "return %s[0]" model.output.name); ""; "" ]
    @ main_lines model
  in
  String.concat "\n" lines ^ "\n"

let () =
  let output_file = if Array.length Sys.argv > 1 then Sys.argv.(1) else "iris_generated.py" in
  let program = python_program Ir_reference.iris in
  Out_channel.with_open_text output_file (fun channel -> Out_channel.output_string channel program);
  Printf.printf "wrote %s\n" output_file
