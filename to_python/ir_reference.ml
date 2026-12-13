open Ir
open Iris_weights

(* The Iris network from reference.py, built by hand in the IR. *)

let x = {
  name = "x";
  kind = Input;
  dim = [1; 4]
}

let z1 = {
  name = "z1";
  kind = Computed;
  dim = [1; 16]
}

let h1 = {
  name = "h1";
  kind = Computed;
  dim = [1; 16]
}

let h2 = {
  name = "h2";
  kind = Computed;
  dim = [1; 8]
}

let h3 = {
  name = "h3";
  kind = Computed;
  dim = [1; 3]
}

(* nn.Linear stores its weight as [out; in], so every Gemm needs transB = true. *)
let linear = Gemm { transB = true; alpha = 1.0 }

(* z1 = add(multiply(x, transpose(W1)), b1) *)
let gemm1 : node = {
  input = [x; w1; b1];
  output = z1;
  operator = linear
}

(* h1 = relu(z1) *)
let relu1 : node = {
  input = [z1];
  output = h1;
  operator = Relu
}

(* h2 = add(multiply(h1, transpose(W2)), b2) *)
let gemm2 : node = {
  input = [h1; w2; b2];
  output = h2;
  operator = linear
}

(* h3 = add(multiply(h2, transpose(W3)), b3) *)
let gemm3 : node = {
  input = [h2; w3; b3];
  output = h3;
  operator = linear
}

let iris : model = {
  x = x;
  nodes = [gemm1; relu1; gemm2; gemm3];
  output = h3
}
