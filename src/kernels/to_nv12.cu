// Blends `value` over `background` by `alpha` (0 = all background, 255 = all value).
__device__ unsigned int blend(unsigned int value, unsigned int background, unsigned int alpha)
{
    return (background * (255 - alpha) + value * alpha + 127) / 255;
}

// Turns a 4:2:2 frame (with optional alpha, composited onto black) into NV12 for the encoder.
// One thread per output chroma sample: it writes the 2x2 luma block it covers and averages
// the two 4:2:2 chroma rows into one.
extern "C" __global__ void to_nv12(
    const unsigned char* __restrict__ y,
    const unsigned char* __restrict__ u,
    const unsigned char* __restrict__ v,
    const unsigned char* __restrict__ a,
    int has_a,
    int w,
    int h,
    unsigned char* __restrict__ out_y,
    int y_pitch,
    unsigned char* __restrict__ out_uv,
    int uv_pitch
)
{
    int cw = w / 2;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cw * (h / 2)) return;
    int r = i / cw;
    int x = i - r * cw;

    unsigned int cu[2], cv[2];
    for (int k = 0; k < 2; k++) {
        int row = 2 * r + k;
        int p = row * w + 2 * x;
        unsigned int a0 = has_a ? a[p] : 255;
        unsigned int a1 = has_a ? a[p + 1] : 255;
        out_y[(size_t)row * y_pitch + 2 * x] = blend(y[p], 16, a0);
        out_y[(size_t)row * y_pitch + 2 * x + 1] = blend(y[p + 1], 16, a1);
        // each chroma sample covers two luma pixels, so use the average of their alphas
        unsigned int ac = (a0 + a1 + 1) / 2;
        int c = row * cw + x;
        cu[k] = blend(u[c], 128, ac);
        cv[k] = blend(v[c], 128, ac);
    }
    out_uv[(size_t)r * uv_pitch + 2 * x] = (cu[0] + cu[1] + 1) >> 1;
    out_uv[(size_t)r * uv_pitch + 2 * x + 1] = (cv[0] + cv[1] + 1) >> 1;
}
