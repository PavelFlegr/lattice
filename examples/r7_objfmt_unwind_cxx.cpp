// Review-7 E2: a C++ exception thrown from a callback must propagate through Lattice
// frames (examples/r7_objfmt_test.lat) to a C++ catch, which must see its callee-saved
// registers restored. Build/run commands: see the header of r7_objfmt_test.lat.
#include <cstdio>
#include <stdexcept>

extern "C" long objfmt_outer(long n);
extern "C" long objfmt_data[2];
long objfmt_data[2] = { 7, 0 };

static int callbacks;

extern "C" long objfmt_cb(long x) {
    callbacks++;
    if (x > 0) throw std::runtime_error("thrown through Lattice frames");
    return x;
}

// The products stay live across the call, so the compiler keeps them in callee-saved
// registers; the catch block only sees them intact if every Lattice frame in between
// told the unwinder where it saved those registers.
__attribute__((noinline)) static long run(long seed) {
    long a = seed * 3, b = seed * 5, c = seed * 7, d = seed * 11, e = seed * 13, f = seed * 17;
    try {
        objfmt_outer(seed);
    } catch (const std::runtime_error &) {
        return a + b + c + d + e + f;
    }
    return -1;
}

int main(int argc, char **) {
    long seed = argc + 1; // not a compile-time constant
    long got = run(seed);
    long want = seed * (3 + 5 + 7 + 11 + 13 + 17);
    std::printf("%s: C++ exception through Lattice frames (got %ld, want %ld, %d callback)\n",
                got == want && callbacks == 1 ? "ok  " : "FAIL", got, want, callbacks);
    return got == want && callbacks == 1 ? 0 : 1;
}
