(module
    (memory (export "memory") 1)

    (func $add (param $x f32) (param $y f32) (result f32)
        local.get $x
        local.get $y
        f32.add
    )
    (export "add" (func $add))



    (func $tensor_add (param $a i32) (param $b i32) (param $out i32) (param $n i32)
        (local $i i32)
        (local $a_i f32)
        (local $b_i f32)
        (block $done
            (loop $next 
                (br_if $done (i32.ge_u (local.get $i) (local.get $n)))
                (local.set $a_i
                    (f32.load
                        (i32.add (local.get $a) (i32.mul (local.get $i) (i32.const 4)))))
                (local.set $b_i
                    (f32.load
                        (i32.add (local.get $b) (i32.mul (local.get $i) (i32.const 4)))))
                (f32.store 
                    (i32.add (local.get $out) (i32.mul (local.get $i) (i32.const 4)))
                    (call $add (local.get $a_i) (local.get $b_i))
                    )

                (local.set $i (i32.add (local.get $i) (i32.const 1)))
                (br $next)
            )
        )
    )
    (export "tensor_add" (func $tensor_add))
)
