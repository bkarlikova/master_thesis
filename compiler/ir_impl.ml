open Ir_types

type shape = int list

type source =
  | By_user                    
  | In_model of float array     
  | Computed_by_node                    

type tensor = {
  name: string;
  shape: shape;
  element_type: element;
  source: source
}

let make_tensor ~name ~shape ?(element_type = Float32) source =
  { name; shape; element_type; source }

type node = {
  name: string;
  operator: operator;
  attributes: (string * attribute) list;
  inputs: tensor list;
  outputs: tensor list;
}

let make_node ~name ~inputs ~outputs ?(attributes = []) operator =
  { name; operator; attributes; inputs; outputs }

type graph = {
  inputs: tensor list;
  outputs: tensor list;
  nodes: node list;
}

