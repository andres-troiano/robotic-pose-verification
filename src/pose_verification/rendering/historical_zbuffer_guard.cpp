// Host guard around the recovered historical zbuffer kernel.
// The kernel itself is compiled from the preserved audit source.
// Nonfinite triangles are omitted. Finite coordinates outside a safe
// integer-cast range refuse the call.

#include <cmath>
#include <vector>

extern "C" void zbuffer(double* tri, int n, int w, int h, float* dst);

extern "C" int historical_zbuffer_guarded(
    double* tri,
    int n,
    int w,
    int h,
    float* dst
) {
    if (tri == nullptr || dst == nullptr || n < 0 || w <= 0 || h <= 0) {
        return 1;
    }
    const double limit = 1.0e8;
    std::vector<double> safe;
    safe.reserve(static_cast<std::size_t>(n) * 9);
    int kept = 0;
    for (int i = 0; i < n; ++i) {
        const double* t = tri + i * 9;
        bool finite = true;
        for (int k = 0; k < 9; ++k) {
            if (!std::isfinite(t[k])) {
                finite = false;
                break;
            }
        }
        if (!finite) {
            continue;
        }
        for (int vertex = 0; vertex < 3; ++vertex) {
            const double u = t[vertex * 3];
            const double v = t[vertex * 3 + 1];
            if (u < -limit || u > limit || v < -limit || v > limit) {
                return 3;
            }
        }
        for (int k = 0; k < 9; ++k) {
            safe.push_back(t[k]);
        }
        kept += 1;
    }
    const int n_pixels = w * h;
    for (int i = 0; i < n_pixels; ++i) {
        dst[i] = 0.0f;
    }
    if (kept > 0) {
        zbuffer(safe.data(), kept, w, h, dst);
    }
    return 0;
}
