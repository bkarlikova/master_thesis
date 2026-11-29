type element = Float32 | Int8 | Int16 | Int32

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

type presence = Single | Optional | Variadic

type parameter = {
  name: string;
  presence: presence;
  param_types: element list;
}

type attribute_kind = Float_kind | Int_kind | Floats_kind | Ints_kind | String_kind

type attribute =
  | Float of float
  | Int of int
  | Floats of float list
  | Ints of int list
  | String of string

type attribute_spec = {
  name: string;
  kind: attribute_kind;
  default: attribute option;
}

type operator_key = { domain: string; op_type: string; since_version: int }

type operator = {
  key: operator_key;
  inputs: parameter list;
  outputs: parameter list;
  attributes: attribute_spec list;
}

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

