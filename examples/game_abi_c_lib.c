#include <math.h>

/* Real C-ABI game helpers (exact same ABI as SDL_FRect / Vec2 / OpenGL) */
typedef struct { float x, y; } Vec2;
typedef struct { float x, y, w, h; } FRect;

float c_vec2_dot(Vec2 a, Vec2 b) {
    return a.x * b.x + a.y * b.y;
}

float c_rect_area(FRect r) {
    return r.w * r.h;
}
