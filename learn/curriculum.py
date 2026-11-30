"""12-lesson interactive .lats curriculum for Lattice."""

LESSONS = [
    {
        "id": "01-hello-fn",
        "title": "01. Hello .lats & Functions",
        "track": "Fundamentals",
        "summary": "Write your first S-expression function, bind locals with (let ...), and return a value.",
        "concept": """
In Lattice's <code>.lats</code> syntax, every expression and declaration is an S-expression: <code>(operator arg1 arg2 ...)</code>.
<ul>
  <li><code>(extern printf (fmt ...))</code> declares an external C function.</li>
  <li><code>(fn name (a b) body...)</code> defines a native x86-64 function (all values are 64-bit words).</li>
  <li><code>(let x expr)</code> binds a local variable, and <code>(return expr)</code> returns from the function.</li>
</ul>
<p><strong>Goal:</strong> Implement <code>(fn add_mul (a b c) ...)</code> so it returns <code>(a + b) * c</code>.</p>
""",
        "starter": """; Lesson 01: Hello .lats & Functions
; Implement add_mul(a, b, c) -> (a + b) * c

(extern printf (fmt ...))

(fn add_mul (a b c)
    ; TODO: compute (a + b) * c and return it
    (return 0))

(fn main ()
    (assert (== (add_mul 2 3 4) 20))
    (assert (== (add_mul 10 5 3) 45))
    (assert (== (add_mul -2 7 6) 30))
    (printf "PASS 01-hello-fn: add_mul(2, 3, 4) = %lld\\n" (add_mul 2 3 4))
    (return 0))
""",
        "solution": """; Lesson 01: Hello .lats & Functions

(extern printf (fmt ...))

(fn add_mul (a b c)
    (let sum (+ a b))
    (return (* sum c)))

(fn main ()
    (assert (== (add_mul 2 3 4) 20))
    (assert (== (add_mul 10 5 3) 45))
    (assert (== (add_mul -2 7 6) 30))
    (printf "PASS 01-hello-fn: add_mul(2, 3, 4) = %lld\\n" (add_mul 2 3 4))
    (return 0))
""",
        "hints": [
            "Use prefix arithmetic: (+ a b) adds a and b, and (* x y) multiplies them.",
            "You can nest expressions directly: (return (* (+ a b) c)) or bind (let sum (+ a b))."
        ],
    },
    {
        "id": "02-control-flow",
        "title": "02. Control Flow (if / while / set)",
        "track": "Fundamentals",
        "summary": "Use (while ...), (if ...), and mutable (set ...) to compute an iterative sum and Fibonacci.",
        "concept": """
Lattice compiles structured control flow straight into clean machine code:
<ul>
  <li><code>(if cond (then ...) (else ...))</code> or <code>(if cond stmt)</code></li>
  <li><code>(while cond body...)</code> loops while <code>cond</code> is non-zero.</li>
  <li><code>(set x new_val)</code> mutates a <code>let</code>-bound variable.</li>
</ul>
<p><strong>Goal:</strong> Implement <code>(fn fib (n) ...)</code> iteratively using <code>while</code> and <code>set</code> so <code>fib(0)=0, fib(1)=1, fib(10)=55</code>.</p>
""",
        "starter": """; Lesson 02: Control Flow
; Implement iterative fib(n) using (while ...) and (set ...)

(extern printf (fmt ...))

(fn fib (n)
    (if (<= n 1) (return n))
    (let a 0)
    (let b 1)
    (let i 2)
    ; TODO: loop while (<= i n), advancing (a, b) -> (b, a + b)
    (return b))

(fn main ()
    (assert (== (fib 0) 0))
    (assert (== (fib 1) 1))
    (assert (== (fib 7) 13))
    (assert (== (fib 10) 55))
    (assert (== (fib 20) 6765))
    (printf "PASS 02-control-flow: fib(20) = %lld\\n" (fib 20))
    (return 0))
""",
        "solution": """; Lesson 02: Control Flow

(extern printf (fmt ...))

(fn fib (n)
    (if (<= n 1) (return n))
    (let a 0)
    (let b 1)
    (let i 2)
    (while (<= i n)
        (let next (+ a b))
        (set a b)
        (set b next)
        (set i (+ i 1)))
    (return b))

(fn main ()
    (assert (== (fib 0) 0))
    (assert (== (fib 1) 1))
    (assert (== (fib 7) 13))
    (assert (== (fib 10) 55))
    (assert (== (fib 20) 6765))
    (printf "PASS 02-control-flow: fib(20) = %lld\\n" (fib 20))
    (return 0))
""",
        "hints": [
            "Inside (while (<= i n) ...), save (let next (+ a b)) before overwriting a and b.",
            "Update with (set a b), (set b next), and (set i (+ i 1))."
        ],
    },
    {
        "id": "03-bitwise-builtins",
        "title": "03. Bitwise Ops & Branchless Builtins",
        "track": "Fundamentals",
        "summary": "Use bit operations, popcnt64, clz64, and branchless (select cond a b).",
        "concept": """
Lattice exposes single-instruction CPU bit primitives directly:
<ul>
  <li>Bitwise operators: <code>&amp;</code>, <code>|</code>, <code>^</code>, <code>&lt;&lt;</code>, <code>&gt;&gt;</code> (arithmetic), <code>&gt;&gt;&gt;</code> (logical unsigned).</li>
  <li>Bit counting: <code>(popcnt64 x)</code>, <code>(clz64 x)</code>, <code>(ctz64 x)</code>, <code>(bswap32 x)</code>.</li>
  <li>Branchless conditional move: <code>(select cond if_true if_false)</code> emits x86 <code>cmovne</code>.</li>
</ul>
<p><strong>Goal:</strong> Implement <code>is_pow2(x)</code> (returns 1 if <code>x &gt; 0</code> and only 1 bit is set, else 0) and branchless <code>clamp_i64(x, lo, hi)</code> using <code>select</code>.</p>
""",
        "starter": """; Lesson 03: Bitwise Ops & Branchless Builtins

(extern printf (fmt ...))

(fn is_pow2 (x)
    ; TODO: return 1 if x > 0 and popcnt64(x) == 1, else 0
    (return 0))

(fn clamp_i64 (x lo hi)
    ; TODO: branchlessly clamp x to [lo, hi] using (select ...)
    (return x))

(fn main ()
    (assert (== (is_pow2 0) 0))
    (assert (== (is_pow2 1) 1))
    (assert (== (is_pow2 64) 1))
    (assert (== (is_pow2 63) 0))
    (assert (== (is_pow2 -8) 0))
    (assert (== (clamp_i64 -5 0 100) 0))
    (assert (== (clamp_i64 42 0 100) 42))
    (assert (== (clamp_i64 999 0 100) 100))
    (printf "PASS 03-bitwise-builtins\\n")
    (return 0))
""",
        "solution": """; Lesson 03: Bitwise Ops & Branchless Builtins

(extern printf (fmt ...))

(fn is_pow2 (x)
    (return (select (&& (> x 0) (== (popcnt64 x) 1)) 1 0)))

(fn clamp_i64 (x lo hi)
    (let t (select (< x lo) lo x))
    (return (select (> t hi) hi t)))

(fn main ()
    (assert (== (is_pow2 0) 0))
    (assert (== (is_pow2 1) 1))
    (assert (== (is_pow2 64) 1))
    (assert (== (is_pow2 63) 0))
    (assert (== (is_pow2 -8) 0))
    (assert (== (clamp_i64 -5 0 100) 0))
    (assert (== (clamp_i64 42 0 100) 42))
    (assert (== (clamp_i64 999 0 100) 100))
    (printf "PASS 03-bitwise-builtins\\n")
    (return 0))
""",
        "hints": [
            "For is_pow2: check (&& (> x 0) (== (popcnt64 x) 1)) — or (== (& x (- x 1)) 0).",
            "For clamp_i64: first (let t (select (< x lo) lo x)), then (select (> t hi) hi t)."
        ],
    },
    {
        "id": "04-memory-arrays",
        "title": "04. Stack Arrays, Globals & Memory",
        "track": "Memory & Data",
        "summary": "Work with typed stack arrays (array N T), indexed access (idx a i), and raw loads/stores.",
        "concept": """
Lattice gives you both typed stack arrays and explicit raw memory operations:
<ul>
  <li><code>(let arr (array 8 i64))</code> allocates 8 zero-overhead <code>i64</code> elements on the stack.</li>
  <li><code>(idx arr i)</code> reads element <code>i</code>; <code>(set (idx arr i) val)</code> writes it.</li>
  <li><code>(load64 ptr)</code> / <code>(store64 ptr val)</code> (plus <code>8</code>/<code>16</code>/<code>32</code> variants) perform raw memory access.</li>
</ul>
<p><strong>Goal:</strong> Implement <code>(fn reverse_i64 (arr n) ...)</code> to reverse an array of <code>n</code> 64-bit integers in-place using <code>load64</code>/<code>store64</code>.</p>
""",
        "starter": """; Lesson 04: Stack Arrays & Raw Memory
; Reverse an array of n i64s in-place via pointer arithmetic + load64/store64

(extern printf (fmt ...))

(fn reverse_i64 (arr n)
    (let lo 0)
    (let hi (- n 1))
    ; TODO: while (< lo hi), swap *(arr + lo*8) and *(arr + hi*8)
    (return 0))

(fn main ()
    (let buf (array 5 i64))
    (set (idx buf 0) 10)
    (set (idx buf 1) 20)
    (set (idx buf 2) 30)
    (set (idx buf 3) 40)
    (set (idx buf 4) 50)
    (reverse_i64 buf 5)
    (assert (== (idx buf 0) 50))
    (assert (== (idx buf 1) 40))
    (assert (== (idx buf 2) 30))
    (assert (== (idx buf 3) 20))
    (assert (== (idx buf 4) 10))
    (printf "PASS 04-memory-arrays: reversed = [%lld, %lld, %lld, %lld, %lld]\\n"
            (idx buf 0) (idx buf 1) (idx buf 2) (idx buf 3) (idx buf 4))
    (return 0))
""",
        "solution": """; Lesson 04: Stack Arrays & Raw Memory

(extern printf (fmt ...))

(fn reverse_i64 (arr n)
    (let lo 0)
    (let hi (- n 1))
    (while (< lo hi)
        (let p_lo (+ arr (* lo 8)))
        (let p_hi (+ arr (* hi 8)))
        (let tmp (load64 p_lo))
        (store64 p_lo (load64 p_hi))
        (store64 p_hi tmp)
        (set lo (+ lo 1))
        (set hi (- hi 1)))
    (return 0))

(fn main ()
    (let buf (array 5 i64))
    (set (idx buf 0) 10)
    (set (idx buf 1) 20)
    (set (idx buf 2) 30)
    (set (idx buf 3) 40)
    (set (idx buf 4) 50)
    (reverse_i64 buf 5)
    (assert (== (idx buf 0) 50))
    (assert (== (idx buf 1) 40))
    (assert (== (idx buf 2) 30))
    (assert (== (idx buf 3) 20))
    (assert (== (idx buf 4) 10))
    (printf "PASS 04-memory-arrays: reversed = [%lld, %lld, %lld, %lld, %lld]\\n"
            (idx buf 0) (idx buf 1) (idx buf 2) (idx buf 3) (idx buf 4))
    (return 0))
""",
        "hints": [
            "Each i64 is 8 bytes, so element k lives at address (+ arr (* k 8)).",
            "Swap with (let tmp (load64 p_lo)), (store64 p_lo (load64 p_hi)), (store64 p_hi tmp)."
        ],
    },
    {
        "id": "05-structs",
        "title": "05. Typed Structs, sizeof & arrow",
        "track": "Memory & Data",
        "summary": "Define C-ABI structs, allocate them on the stack, and read/write fields with (arrow p field).",
        "concept": """
Structs in <code>.lats</code> have exact C-compatible layout:
<ul>
  <li><code>(struct Vec2 (x i64) (y i64))</code> defines a struct.</li>
  <li><code>(let p (struct Vec2))</code> allocates a <code>Vec2</code> on the stack and binds <code>p</code> to its pointer.</li>
  <li><code>(arrow p x)</code> reads <code>p-&gt;x</code>; <code>(set (arrow p x) 10)</code> writes it.</li>
  <li><code>(sizeof Vec2)</code> and <code>(offsetof Vec2 y)</code> evaluate at compile time.</li>
</ul>
<p><strong>Goal:</strong> Implement <code>(fn dot2 ((a Vec2) (b Vec2)) ...)</code> to return <code>a-&gt;x * b-&gt;x + a-&gt;y * b-&gt;y</code>.</p>
""",
        "starter": """; Lesson 05: Typed Structs

(extern printf (fmt ...))

(struct Vec2
    (x i64)
    (y i64))

(fn dot2 ((a Vec2) (b Vec2))
    ; TODO: return a->x * b->x + a->y * b->y using (arrow ...)
    (return 0))

(fn main ()
    (assert (== (sizeof Vec2) 16))
    (assert (== (offsetof Vec2 y) 8))
    (let u (struct Vec2))
    (let v (struct Vec2))
    (set (arrow u x) 3)
    (set (arrow u y) 4)
    (set (arrow v x) 5)
    (set (arrow v y) -2)
    (let d (dot2 u v))
    (assert (== d 7))
    (printf "PASS 05-structs: dot2 = %lld (sizeof=%lld)\\n" d (sizeof Vec2))
    (return 0))
""",
        "solution": """; Lesson 05: Typed Structs

(extern printf (fmt ...))

(struct Vec2
    (x i64)
    (y i64))

(fn dot2 ((a Vec2) (b Vec2))
    (return (+ (* (arrow a x) (arrow b x))
               (* (arrow a y) (arrow b y)))))

(fn main ()
    (assert (== (sizeof Vec2) 16))
    (assert (== (offsetof Vec2 y) 8))
    (let u (struct Vec2))
    (let v (struct Vec2))
    (set (arrow u x) 3)
    (set (arrow u y) 4)
    (set (arrow v x) 5)
    (set (arrow v y) -2)
    (let d (dot2 u v))
    (assert (== d 7))
    (printf "PASS 05-structs: dot2 = %lld (sizeof=%lld)\\n" d (sizeof Vec2))
    (return 0))
""",
        "hints": [
            "Read a struct field with (arrow a x).",
            "Combine them with (+ (* (arrow a x) (arrow b x)) (* (arrow a y) (arrow b y)))."
        ],
    },
    {
        "id": "06-floats",
        "title": "06. Floating-Point Math (f32 & f64)",
        "track": "Memory & Data",
        "summary": "Compute with explicit scalar SSE f32 and f64 builtins.",
        "concept": """
Because Lattice values are untyped 64-bit registers, floating-point operations are explicit so there are never hidden conversions:
<ul>
  <li><code>f32_from_int</code>, <code>f32_to_int</code>, <code>f32_add</code>, <code>f32_sub</code>, <code>f32_mul</code>, <code>f32_div</code>, <code>f32_sqrt</code>, <code>f32_min</code>, <code>f32_max</code>.</li>
  <li>Same family for <code>f64_*</code> (plus <code>f64_abs</code>, <code>f64_neg</code>, <code>f64_lt</code>, <code>f64_gt</code>).</li>
</ul>
<p><strong>Goal:</strong> Implement <code>hypot_int(a, b)</code> that converts integers <code>a, b</code> to <code>f32</code>, computes <code>sqrt(a*a + b*b)</code>, and converts back to integer via <code>f32_to_int</code>.</p>
""",
        "starter": """; Lesson 06: Floating-Point Math (f32)

(extern printf (fmt ...))

(fn hypot_int (a b)
    ; TODO: compute f32_to_int(f32_sqrt(a*a + b*b))
    (return 0))

(fn main ()
    (assert (== (hypot_int 3 4) 5))
    (assert (== (hypot_int 5 12) 13))
    (assert (== (hypot_int 8 15) 17))
    (printf "PASS 06-floats: hypot(8, 15) = %lld\\n" (hypot_int 8 15))
    (return 0))
""",
        "solution": """; Lesson 06: Floating-Point Math (f32)

(extern printf (fmt ...))

(fn hypot_int (a b)
    (let fa (f32_from_int a))
    (let fb (f32_from_int b))
    (let sum (f32_add (f32_mul fa fa) (f32_mul fb fb)))
    (return (f32_to_int (f32_sqrt sum))))

(fn main ()
    (assert (== (hypot_int 3 4) 5))
    (assert (== (hypot_int 5 12) 13))
    (assert (== (hypot_int 8 15) 17))
    (printf "PASS 06-floats: hypot(8, 15) = %lld\\n" (hypot_int 8 15))
    (return 0))
""",
        "hints": [
            "Convert each integer with (let fa (f32_from_int a)).",
            "Square and add with (f32_add (f32_mul fa fa) (f32_mul fb fb)), then apply f32_sqrt and f32_to_int."
        ],
    },
    {
        "id": "07-defmacro",
        "title": "07. Hygienic Compile-Time Macros",
        "track": "Systems & Safety",
        "summary": "Build zero-cost abstractions with (defmacro name (args...) body).",
        "concept": """
Because <code>.lats</code> is an S-expression language, it supports hygienic compile-time macros via <code>(defmacro ...)</code>:
<ul>
  <li>Macros expand on the AST before codegen — zero runtime call overhead.</li>
  <li>Example: <code>(defmacro square (x) (* x x))</code>.</li>
</ul>
<p><strong>Goal:</strong> Define <code>(defmacro align_up (val align) ...)</code> that rounds <code>val</code> up to the next multiple of power-of-two <code>align</code>: <code>(val + align - 1) &amp; ~(align - 1)</code>.</p>
""",
        "starter": """; Lesson 07: Compile-Time Macros (defmacro)

(extern printf (fmt ...))

; TODO: define (defmacro align_up (val align) ...)
; Formula for power-of-two align: (& (+ val (- align 1)) (~ (- align 1)))
(defmacro align_up (val align)
    val)

(fn main ()
    (assert (== (align_up 0 16) 0))
    (assert (== (align_up 1 16) 16))
    (assert (== (align_up 16 16) 16))
    (assert (== (align_up 17 16) 32))
    (assert (== (align_up 4097 4096) 8192))
    (printf "PASS 07-defmacro: align_up(4097, 4096) = %lld\\n" (align_up 4097 4096))
    (return 0))
""",
        "solution": """; Lesson 07: Compile-Time Macros (defmacro)

(extern printf (fmt ...))

(defmacro align_up (val align)
    (& (+ val (- align 1)) (~ (- align 1))))

(fn main ()
    (assert (== (align_up 0 16) 0))
    (assert (== (align_up 1 16) 16))
    (assert (== (align_up 16 16) 16))
    (assert (== (align_up 17 16) 32))
    (assert (== (align_up 4097 4096) 8192))
    (printf "PASS 07-defmacro: align_up(4097, 4096) = %lld\\n" (align_up 4097 4096))
    (return 0))
""",
        "hints": [
            "Bitwise NOT in .lats is (~ x).",
            "Replace the macro body with (& (+ val (- align 1)) (~ (- align 1)))."
        ],
    },
    {
        "id": "08-safe-fn",
        "title": "08. @safe Memory-Safe Functions",
        "track": "Systems & Safety",
        "summary": "Write bounds-checked, pointer-arithmetic-free code inside (fn @safe ...).",
        "concept": """
Functions annotated with <code>@safe</code> forbid raw <code>load*</code>/<code>store*</code> and automatically emit bounds checks on typed arrays:
<ul>
  <li><code>(fn @safe sum_arr () ...)</code> is verified at compile time to never use raw pointers.</li>
  <li>Every <code>(idx arr i)</code> inside <code>@safe</code> is automatically bounds-checked against the array length.</li>
</ul>
<p><strong>Goal:</strong> Complete the <code>@safe</code> function <code>sum_squares()</code> that fills an 8-element <code>i64</code> array with <code>i * i</code> and returns their sum (<code>0+1+4+9+16+25+36+49 = 140</code>).</p>
""",
        "starter": """; Lesson 08: @safe Memory-Safe Functions

(extern printf (fmt ...))

(fn @safe sum_squares ()
    (let arr (array 8 i64))
    (let i 0)
    ; TODO: fill (idx arr i) = (* i i) for i in 0..7
    ; then sum all elements into total and return total
    (let total 0)
    (return total))

(fn main ()
    (let s (sum_squares))
    (assert (== s 140))
    (printf "PASS 08-safe-fn: sum_squares = %lld\\n" s)
    (return 0))
""",
        "solution": """; Lesson 08: @safe Memory-Safe Functions

(extern printf (fmt ...))

(fn @safe sum_squares ()
    (let arr (array 8 i64))
    (let i 0)
    (while (< i 8)
        (set (idx arr i) (* i i))
        (set i (+ i 1)))
    (let total 0)
    (set i 0)
    (while (< i 8)
        (set total (+ total (idx arr i)))
        (set i (+ i 1)))
    (return total))

(fn main ()
    (let s (sum_squares))
    (assert (== s 140))
    (printf "PASS 08-safe-fn: sum_squares = %lld\\n" s)
    (return 0))
""",
        "hints": [
            "Write elements safely using (set (idx arr i) (* i i)) inside (while (< i 8) ...).",
            "Sum them safely with (set total (+ total (idx arr i)))."
        ],
    },
    {
        "id": "09-hw-primitives",
        "title": "09. Hardware Atomics, CRC32 & 128-bit Mul",
        "track": "Systems & Safety",
        "summary": "Use hardware crc32q, atomic_add32/cas64, and 128-bit high-multiply umulh64.",
        "concept": """
Lattice exposes systems &amp; crypto hardware instructions directly without inline assembly:
<ul>
  <li><code>(crc32q seed val)</code> — hardware SSE4.2 CRC32C hash instruction.</li>
  <li><code>(cas64 ptr expected desired)</code> and <code>(atomic_add32 ptr delta)</code> — lock-prefixed atomics.</li>
  <li><code>(umulh64 a b)</code> — upper 64 bits of unsigned 64x64-&gt;128-bit multiplication (<code>mul</code>).</li>
</ul>
<p><strong>Goal:</strong> Implement <code>atomic_bump_and_hash(cell, delta)</code>: atomically add <code>delta</code> to the 32-bit counter at <code>cell</code> using <code>atomic_add32</code>, then return <code>(crc32q 0 new_val)</code> where <code>new_val = old + delta</code>.</p>
""",
        "starter": """; Lesson 09: Hardware Primitives

(extern printf (fmt ...))

(global COUNTER 64 (align 64))

(fn atomic_bump_and_hash (cell delta)
    ; TODO: use atomic_add32(cell, delta), compute new_val = old + delta,
    ; and return (crc32q 0 new_val)
    (return 0))

(fn main ()
    (store32 COUNTER 10)
    (let h1 (atomic_bump_and_hash COUNTER 5))
    (assert (== (load32 COUNTER) 15))
    (assert (== h1 (crc32q 0 15)))
    ; Also check 128-bit unsigned high multiply: (2^32) * (2^32) >> 64 == 1
    (assert (== (umulh64 4294967296 4294967296) 1))
    (printf "PASS 09-hw-primitives: counter=%lld crc32=0x%llx\\n" (load32 COUNTER) h1)
    (return 0))
""",
        "solution": """; Lesson 09: Hardware Primitives

(extern printf (fmt ...))

(global COUNTER 64 (align 64))

(fn atomic_bump_and_hash (cell delta)
    (let old (atomic_add32 cell delta))
    (let new_val (+ old delta))
    (return (crc32q 0 new_val)))

(fn main ()
    (store32 COUNTER 10)
    (let h1 (atomic_bump_and_hash COUNTER 5))
    (assert (== (load32 COUNTER) 15))
    (assert (== h1 (crc32q 0 15)))
    (assert (== (umulh64 4294967296 4294967296) 1))
    (printf "PASS 09-hw-primitives: counter=%lld crc32=0x%llx\\n" (load32 COUNTER) h1)
    (return 0))
""",
        "hints": [
            "atomic_add32(cell, delta) returns the PREVIOUS value before adding delta.",
            "Compute (let new_val (+ old delta)) and return (crc32q 0 new_val)."
        ],
    },
    {
        "id": "10-avx2-simd",
        "title": "10. Explicit AVX2 SIMD (f32x8)",
        "track": "SIMD & GPU",
        "summary": "Process 8 floats per instruction using f32x8_load, f32x8_fma, and f32x8_hsum.",
        "concept": """
Instead of hoping an auto-vectorizer fires, Lattice gives you explicit 256-bit AVX2 vector primitives that map 1:1 to <code>ymm</code> registers:
<ul>
  <li><code>(f32x8_load ptr)</code> / <code>(f32x8_store ptr v)</code> — load/store 8 packed <code>f32</code>s.</li>
  <li><code>(f32x8_fma a b c)</code> — fused multiply-add <code>a * b + c</code> in 1 instruction.</li>
  <li><code>(f32x8_hsum v)</code> — horizontal sum of all 8 lanes returning a scalar <code>f32</code>.</li>
</ul>
<p><strong>Goal:</strong> Implement <code>dot8_avx2(a, b)</code> to compute the dot product of two 8-float arrays using <code>f32x8_load</code>, <code>f32x8_mul</code>, and <code>f32x8_hsum</code>, returning <code>f32_to_int</code>.</p>
""",
        "starter": """; Lesson 10: Explicit AVX2 SIMD (f32x8)

(extern printf (fmt ...))

(global A_VEC 32 (align 32))
(global B_VEC 32 (align 32))

(fn dot8_avx2 (a b)
    ; TODO: load va = f32x8_load(a), vb = f32x8_load(b),
    ; multiply them with f32x8_mul, sum with f32x8_hsum, convert with f32_to_int
    (return 0))

(fn main ()
    (let i 0)
    (while (< i 8)
        (store32 (+ A_VEC (* i 4)) (f32_from_int (+ i 1)))
        (store32 (+ B_VEC (* i 4)) (f32_from_int 2))
        (set i (+ i 1)))
    ; (1+2+3+4+5+6+7+8) * 2 = 72
    (let d (dot8_avx2 A_VEC B_VEC))
    (assert (== d 72))
    (printf "PASS 10-avx2-simd: dot8 = %lld\\n" d)
    (return 0))
""",
        "solution": """; Lesson 10: Explicit AVX2 SIMD (f32x8)

(extern printf (fmt ...))

(global A_VEC 32 (align 32))
(global B_VEC 32 (align 32))

(fn dot8_avx2 (a b)
    (let va (f32x8_load a))
    (let vb (f32x8_load b))
    (let prod (f32x8_mul va vb))
    (return (f32_to_int (f32x8_hsum prod))))

(fn main ()
    (let i 0)
    (while (< i 8)
        (store32 (+ A_VEC (* i 4)) (f32_from_int (+ i 1)))
        (store32 (+ B_VEC (* i 4)) (f32_from_int 2))
        (set i (+ i 1)))
    (let d (dot8_avx2 A_VEC B_VEC))
    (assert (== d 72))
    (printf "PASS 10-avx2-simd: dot8 = %lld\\n" d)
    (return 0))
""",
        "hints": [
            "Load both 8-float vectors with (let va (f32x8_load a)) and (let vb (f32x8_load b)).",
            "Multiply with (f32x8_mul va vb), reduce with (f32x8_hsum prod), and convert with (f32_to_int ...)."
        ],
    },
    {
        "id": "11-dataflow-plan",
        "title": "11. Dataflow Kernels & AVX2 Plans",
        "track": "SIMD & GPU",
        "summary": "Separate math (kernel) from memory layout & vectorization (plan).",
        "concept": """
Lattice's Plane-1/2 dataflow model separates <em>what</em> you compute (<code>kernel</code>) from <em>how</em> it executes (<code>plan</code>):
<ul>
  <li><code>(table Vec (x f32) (y f32) (out f32))</code> declares typed streams.</li>
  <li><code>(kernel saxpy ((v table Vec) (a f32)) ...)</code> writes element-wise math using <code>(field v x)</code>.</li>
  <li><code>(plan saxpy_avx2 saxpy (layout v soa) (vectorize avx2) (fma on))</code> compiles it into a callable AVX2 function!</li>
</ul>
<p><strong>Goal:</strong> Complete the <code>saxpy</code> kernel so <code>v.out = v.x * a + v.y</code>.</p>
""",
        "starter": """; Lesson 11: Dataflow Kernels & AVX2 Plans

(extern printf (fmt ...))

(table Vec
    (x f32)
    (y f32)
    (out f32))

(kernel saxpy ((v table Vec) (a f32))
    ; TODO: set (field v out) to (+ (* (field v x) a) (field v y))
    (set (field v out) (field v x)))

(plan saxpy_avx2 saxpy
    (layout v soa)
    (vectorize avx2)
    (fma on))

(global GX 1024 (align 32))
(global GY 1024 (align 32))
(global GO 1024 (align 32))

(fn main ()
    (let i 0)
    (while (< i 256)
        (store32 (+ GX (* i 4)) (f32_from_int i))
        (store32 (+ GY (* i 4)) 5.0)
        (set i (+ i 1)))
    (let streams (array 3 i64))
    (set (idx streams 0) GX)
    (set (idx streams 1) GY)
    (set (idx streams 2) GO)
    (let scalars (array 1 u32))
    (store32 scalars 3.0)
    (saxpy_avx2 streams scalars 0 256)
    ; For i=100: 100 * 3 + 5 = 305
    (let v100 (f32_to_int (load32 (+ GO (* 100 4)))))
    (assert (== v100 305))
    (printf "PASS 11-dataflow-plan: out[100] = %lld\\n" v100)
    (return 0))
""",
        "solution": """; Lesson 11: Dataflow Kernels & AVX2 Plans

(extern printf (fmt ...))

(table Vec
    (x f32)
    (y f32)
    (out f32))

(kernel saxpy ((v table Vec) (a f32))
    (set (field v out) (+ (* (field v x) a) (field v y))))

(plan saxpy_avx2 saxpy
    (layout v soa)
    (vectorize avx2)
    (fma on))

(global GX 1024 (align 32))
(global GY 1024 (align 32))
(global GO 1024 (align 32))

(fn main ()
    (let i 0)
    (while (< i 256)
        (store32 (+ GX (* i 4)) (f32_from_int i))
        (store32 (+ GY (* i 4)) 5.0)
        (set i (+ i 1)))
    (let streams (array 3 i64))
    (set (idx streams 0) GX)
    (set (idx streams 1) GY)
    (set (idx streams 2) GO)
    (let scalars (array 1 u32))
    (store32 scalars 3.0)
    (saxpy_avx2 streams scalars 0 256)
    (let v100 (f32_to_int (load32 (+ GO (* 100 4)))))
    (assert (== v100 305))
    (printf "PASS 11-dataflow-plan: out[100] = %lld\\n" v100)
    (return 0))
""",
        "hints": [
            "Read fields inside a kernel with (field v x) and (field v y).",
            "Write (set (field v out) (+ (* (field v x) a) (field v y)))."
        ],
    },
    {
        "id": "12-unified-spirv",
        "title": "12. Unified CPU + Embedded SPIR-V",
        "track": "SIMD & GPU",
        "summary": "Share one Plane-0 struct with a Vulkan SPIR-V shader and inspect the embedded .spv bytes at runtime.",
        "concept": """
Lattice's superpower is compiling CPU host code and Vulkan SPIR-V shaders in a single file with zero external tools:
<ul>
  <li>Compatible Plane-0 <code>(struct ...)</code> types are <strong>auto-mirrored</strong> as shader tables — <code>sizeof(FrameUBO)</code> on CPU matches the GPU UBO layout byte-for-byte.</li>
  <li><code>(plan my_shader my_kernel (target spirv_compute) (workgroup 64))</code> embeds the compiled SPIR-V binary directly into <code>.rodata</code>.</li>
  <li>Host code reads it via <code>(spirv_ptr my_shader)</code> and <code>(spirv_len my_shader)</code>.</li>
</ul>
<p><strong>Goal:</strong> Add the <code>(plan scale_spv ...)</code> targeting <code>spirv_compute</code> (workgroup 64), then fetch its pointer and byte length in <code>main</code> and verify the SPIR-V magic word <code>0x07230203</code>.</p>
""",
        "starter": """; Lesson 12: Unified CPU + Embedded SPIR-V Shader

(extern printf (fmt ...))

; Defined ONCE as a Plane-0 struct, auto-mirrored into the SPIR-V shader!
(struct BufF32
    (val f32))

(kernel scale_comp ((b table BufF32) (k f32))
    (set (field b val) (* (field b val) k)))

; TODO: add (plan scale_spv scale_comp (target spirv_compute) (workgroup 64))

(fn main ()
    ; TODO: replace 0s with (spirv_ptr scale_spv) and (spirv_len scale_spv)
    (let spv_p 0)
    (let spv_n 0)
    (assert (!= spv_p 0))
    (assert (> spv_n 20))
    (assert (== (& spv_n 3) 0))
    (let magic (load32 spv_p))
    (assert (== magic 0x07230203))
    (printf "PASS 12-unified-spirv: embedded %lld bytes (magic 0x%08x, sizeof(BufF32)=%lld)\\n"
            spv_n magic (sizeof BufF32))
    (return 0))
""",
        "solution": """; Lesson 12: Unified CPU + Embedded SPIR-V Shader

(extern printf (fmt ...))

(struct BufF32
    (val f32))

(kernel scale_comp ((b table BufF32) (k f32))
    (set (field b val) (* (field b val) k)))

(plan scale_spv scale_comp
    (target spirv_compute)
    (workgroup 64))

(fn main ()
    (let spv_p (spirv_ptr scale_spv))
    (let spv_n (spirv_len scale_spv))
    (assert (!= spv_p 0))
    (assert (> spv_n 20))
    (assert (== (& spv_n 3) 0))
    (let magic (load32 spv_p))
    (assert (== magic 0x07230203))
    (printf "PASS 12-unified-spirv: embedded %lld bytes (magic 0x%08x, sizeof(BufF32)=%lld)\\n"
            spv_n magic (sizeof BufF32))
    (return 0))
""",
        "hints": [
            "Add the plan: (plan scale_spv scale_comp (target spirv_compute) (workgroup 64)).",
            "In main, bind (let spv_p (spirv_ptr scale_spv)) and (let spv_n (spirv_len scale_spv))."
        ],
    },
]

PLAYGROUND_STARTER = """; Lattice .lats Playground — press Ctrl+Enter to compile & run!
(extern printf (fmt ...))

(fn main ()
    (let i 1)
    (let sum 0)
    (while (<= i 10)
        (set sum (+ sum i))
        (set i (+ i 1)))
    (printf "Sum 1..10 = %lld\\n" sum)
    (return 0))
"""
