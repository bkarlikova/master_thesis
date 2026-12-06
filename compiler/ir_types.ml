type element = Float32 | Int8 | Int16 | Int32


(* Attributes are usually scalors, dimentions, kernels, padding,... *)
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


(* parameters are inouts and outputs of nodes *)
type presence = Single | Optional | Variadic
(*
single - A,B for Gemm, X for Reli
optional - C (bias) for Gemm, hidden states in RNN
variadic - sum, concat, ...
*)

type parameter = {
  name: string;
  presence: presence;
  param_types: element list;
}



type operator_key = { domain: string; op_type: string; since_version: int }

type operator = {
  key: operator_key;
  inputs: parameter list;
  outputs: parameter list;
  attributes: attribute_spec list;
}
