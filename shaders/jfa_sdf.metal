#include <metal_stdlib>
using namespace metal;

// ============================================================================
// metal-jfa-sdf-2d
// Apple Metal GPU Jump Flooding Algorithm (JFA, 1+JFA, JFA+2) 2D Euclidean
// Signed Distance Field Builder (4 B packed uint32 seed coordinates) vs.
// Exact Brute-Force GPU Euclidean Distance Transform Reference.
// ============================================================================

#define EMPTY_SEED 0xFFFFFFFFu

struct JFAParams {
    uint width;
    uint height;
    int  step;
    uint pad;
};

struct BruteParams {
    uint width;
    uint height;
    uint seedCount;
    uint yOffset;
};

// ----------------------------------------------------------------------------
// 1. Single Jump-Flooding Pass (3x3 neighborhood at stride `step`)
// ----------------------------------------------------------------------------
kernel void jfa_step_kernel(
    device const uint*  inSeeds  [[buffer(0)]],
    device uint*        outSeeds [[buffer(1)]],
    constant JFAParams& p        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint x = gid.x;
    uint y = gid.y;
    if (x >= p.width || y >= p.height) return;

    int ix = int(x);
    int iy = int(y);
    int w = int(p.width);
    int h = int(p.height);
    int step = p.step;

    uint bestSeed = EMPTY_SEED;
    uint bestDistSq = 0xFFFFFFFFu;

    for (int dy = -1; dy <= 1; ++dy) {
        int ny = iy + dy * step;
        if (ny < 0 || ny >= h) continue;
        uint rowBase = uint(ny) * p.width;
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = ix + dx * step;
            if (nx < 0 || nx >= w) continue;
            uint cand = inSeeds[rowBase + uint(nx)];
            if (cand == EMPTY_SEED) continue;

            int sx = int(cand >> 16u);
            int sy = int(cand & 0xFFFFu);
            int ddx = ix - sx;
            int ddy = iy - sy;
            uint d2 = uint(ddx * ddx + ddy * ddy);
            if (d2 < bestDistSq || (d2 == bestDistSq && cand < bestSeed)) {
                bestDistSq = d2;
                bestSeed = cand;
            }
        }
    }

    outSeeds[y * p.width + x] = bestSeed;
}

// ----------------------------------------------------------------------------
// 2. Finalize Packed Nearest-Seed Coordinates -> Signed Euclidean Distance
// ----------------------------------------------------------------------------
kernel void jfa_to_sdf_kernel(
    device const uint*  seeds      [[buffer(0)]],
    device const uchar* insideMask [[buffer(1)]],
    device float*       sdfOut     [[buffer(2)]],
    constant JFAParams& p          [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint x = gid.x;
    uint y = gid.y;
    if (x >= p.width || y >= p.height) return;

    uint idx = y * p.width + x;
    uint s = seeds[idx];
    if (s == EMPTY_SEED) {
        sdfOut[idx] = 1e20f;
        return;
    }
    int sx = int(s >> 16u);
    int sy = int(s & 0xFFFFu);
    float dx = float(int(x) - sx);
    float dy = float(int(y) - sy);
    float dist = sqrt(dx * dx + dy * dy);
    sdfOut[idx] = (insideMask[idx] != 0u) ? -dist : dist;
}

// ----------------------------------------------------------------------------
// 3. Exact Brute-Force GPU Euclidean Distance Transform / SDF Reference
//    Tests every pixel against all M packed seed coordinates directly.
// ----------------------------------------------------------------------------
kernel void bruteforce_sdf_kernel(
    device const uint*    seedList   [[buffer(0)]],
    device const uchar*   insideMask [[buffer(1)]],
    device float*         sdfOut     [[buffer(2)]],
    constant BruteParams& p          [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint x = gid.x;
    uint y = gid.y + p.yOffset;
    if (x >= p.width || y >= p.height) return;

    int ix = int(x);
    int iy = int(y);
    uint bestDistSq = 0xFFFFFFFFu;
    uint count = p.seedCount;

    for (uint i = 0u; i < count; ++i) {
        uint s = seedList[i];
        int sx = int(s >> 16u);
        int sy = int(s & 0xFFFFu);
        int dx = ix - sx;
        int dy = iy - sy;
        uint d2 = uint(dx * dx + dy * dy);
        if (d2 < bestDistSq) {
            bestDistSq = d2;
        }
    }

    uint idx = y * p.width + x;
    float dist = sqrt(float(bestDistSq));
    sdfOut[idx] = (insideMask[idx] != 0u) ? -dist : dist;
}
