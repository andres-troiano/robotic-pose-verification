// C++17 triangle depth rasterizer matching the locked Python reference.
// Pixel centres sit at integer coordinates. Depth is perspective-correct
// camera Z in millimetres. Compilation is opt-in and is not part of import.

#include <cmath>
#include <cstdint>
#include <limits>

namespace {

constexpr double kNearZMm = 1e-6;
constexpr double kDegenerateArea = 1e-12;
constexpr double kEdgeTolerance = 1e-9;

bool finite3(double a, double b, double c) {
    return std::isfinite(a) && std::isfinite(b) && std::isfinite(c);
}

}  // namespace

extern "C" int render_projected_depth(
    const double* u,
    const double* v,
    const double* z,
    int n_vertices,
    const std::int32_t* faces,
    int n_faces,
    int width,
    int height,
    double* depth,
    int* skipped_nonpositive_triangles
) {
    if (u == nullptr || v == nullptr || z == nullptr || faces == nullptr ||
        depth == nullptr || skipped_nonpositive_triangles == nullptr) {
        return 1;
    }
    if (n_vertices < 0 || n_faces < 0 || width <= 0 || height <= 0) {
        return 2;
    }

    const int n_pixels = width * height;
    const double inf = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_pixels; ++i) {
        depth[i] = inf;
    }

    int skipped = 0;
    for (int face_index = 0; face_index < n_faces; ++face_index) {
        const std::int32_t i0 = faces[face_index * 3];
        const std::int32_t i1 = faces[face_index * 3 + 1];
        const std::int32_t i2 = faces[face_index * 3 + 2];
        if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= n_vertices || i1 >= n_vertices ||
            i2 >= n_vertices) {
            return 3;
        }

        const double z0 = z[i0];
        const double z1 = z[i1];
        const double z2 = z[i2];
        const double u0 = u[i0];
        const double u1 = u[i1];
        const double u2 = u[i2];
        const double v0 = v[i0];
        const double v1 = v[i1];
        const double v2 = v[i2];
        if (z0 <= kNearZMm || z1 <= kNearZMm || z2 <= kNearZMm ||
            !finite3(u0, u1, u2) || !finite3(v0, v1, v2)) {
            skipped += 1;
            continue;
        }

        const double min_u = std::fmin(u0, std::fmin(u1, u2));
        const double max_u = std::fmax(u0, std::fmax(u1, u2));
        const double min_v = std::fmin(v0, std::fmin(v1, v2));
        const double max_v = std::fmax(v0, std::fmax(v1, v2));
        if (!finite3(min_u, max_u, min_v) || !std::isfinite(max_v)) {
            skipped += 1;
            continue;
        }

        // Clip in floating point before integer conversion.
        double clip_min_u = std::floor(min_u);
        double clip_max_u = std::ceil(max_u);
        double clip_min_v = std::floor(min_v);
        double clip_max_v = std::ceil(max_v);
        if (clip_min_u < 0.0) {
            clip_min_u = 0.0;
        }
        if (clip_min_v < 0.0) {
            clip_min_v = 0.0;
        }
        if (clip_max_u > static_cast<double>(width - 1)) {
            clip_max_u = static_cast<double>(width - 1);
        }
        if (clip_max_v > static_cast<double>(height - 1)) {
            clip_max_v = static_cast<double>(height - 1);
        }
        if (clip_min_u > clip_max_u || clip_min_v > clip_max_v) {
            continue;
        }
        if (clip_min_u < static_cast<double>(std::numeric_limits<int>::min()) ||
            clip_max_u > static_cast<double>(std::numeric_limits<int>::max()) ||
            clip_min_v < static_cast<double>(std::numeric_limits<int>::min()) ||
            clip_max_v > static_cast<double>(std::numeric_limits<int>::max())) {
            return 4;
        }

        const int x0 = static_cast<int>(clip_min_u);
        const int x1 = static_cast<int>(clip_max_u);
        const int y0 = static_cast<int>(clip_min_v);
        const int y1 = static_cast<int>(clip_max_v);

        const double denom = (v1 - v2) * (u0 - u2) + (u2 - u1) * (v0 - v2);
        if (std::fabs(denom) < kDegenerateArea) {
            continue;
        }

        const double inv_z0 = 1.0 / z0;
        const double inv_z1 = 1.0 / z1;
        const double inv_z2 = 1.0 / z2;
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const double px = static_cast<double>(x);
                const double py = static_cast<double>(y);
                const double w0 =
                    ((v1 - v2) * (px - u2) + (u2 - u1) * (py - v2)) / denom;
                const double w1 =
                    ((v2 - v0) * (px - u2) + (u0 - u2) * (py - v2)) / denom;
                const double w2 = 1.0 - w0 - w1;
                if (!(w0 >= -kEdgeTolerance && w1 >= -kEdgeTolerance &&
                      w2 >= -kEdgeTolerance)) {
                    continue;
                }
                const double interp_inv_z = w0 * inv_z0 + w1 * inv_z1 + w2 * inv_z2;
                const double interp_z =
                    interp_inv_z > 0.0 ? 1.0 / interp_inv_z : inf;
                if (!std::isfinite(interp_z) || interp_z <= kNearZMm) {
                    continue;
                }
                double& current = depth[y * width + x];
                if (interp_z < current) {
                    current = interp_z;
                }
            }
        }
    }

    *skipped_nonpositive_triangles = skipped;
    return 0;
}
