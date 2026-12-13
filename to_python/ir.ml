
type operator = 
  | Gemm of {transB: bool; alpha: float }
  | Relu

type kind =
  | Input                     
  | Weight of float list

type tensor = {
  name: string;
  kind: kind;
  dim: int list;
}

let rec in_range dims index =
  match dims, index with
  | [], [] -> true
  | d :: rest_dims, i :: rest_index -> 0 <= i && i < d && in_range rest_dims rest_index
  | _ -> false

let rec position dims index acc =
  match dims, index with
  | [], [] -> acc
  | d :: rest_dims, i :: rest_index -> position rest_dims rest_index ((acc * d) + i)
  | _ -> failwith "position: index and shape have different lengths"


let at t index =
  match t.kind with
  | Weight values ->
    if not (in_range t.dim index) then failwith ("at: index out of range in " ^ t.name);
    List.nth values (position t.dim index 0)
  | Input -> failwith ("at: " ^ t.name ^ " has no values at compile time")

type node = {
  input: string list;
  output: string;
  operator: operator
}

type model = {
  x: tensor;
  weights: tensor list;
  nodes: node list;
  output: string;
}

