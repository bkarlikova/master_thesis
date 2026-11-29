open Onnx.Onnx

let file = "../models/outputs/iris.onnx"

let load_model path : (ModelProto.t, string) result =
  match In_channel.with_open_bin path In_channel.input_all with
  | exception Sys_error message -> Error message
  | bytes -> (
      match ModelProto.from_proto (Ocaml_protoc_plugin.Reader.create bytes) with
      | Ok model -> Ok model
      | Error error -> Error (Ocaml_protoc_plugin.Result.show_error error)
      | exception Failure message -> Error message)

let print_node (node : NodeProto.t) =
  Printf.printf "%s(%s) -> %s\n"
    (Option.value node.op_type ~default:"?")
    (String.concat ", " node.input)
    (String.concat ", " node.output)

let () =
  match load_model file with
  | Error message ->
      prerr_endline ("cannot load " ^ file ^ ": " ^ message);
  | Ok model -> (
    match model.graph with
    | Some graph -> List.iter print_node graph.node
    | _ -> exit 1)