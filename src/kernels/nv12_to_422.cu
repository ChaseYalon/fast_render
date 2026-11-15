// Splits NV12's interleaved 4:2:0 chroma into separate 4:2:2 U and V planes by repeating each row.
extern "C" __global__ void nv12_to_422(
    const unsigned char* __restrict__ uv,
    int pitch,
    int cw,
    int h,
    unsigned char* __restrict__ u,
    unsigned char* __restrict__ v
)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cw * h) return;
    int r = i / cw;
    int x = i - r * cw;
    const unsigned char* src = uv + (size_t)(r / 2) * pitch + 2 * x;
    u[i] = src[0];
    v[i] = src[1];
}
