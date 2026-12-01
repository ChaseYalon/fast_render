// Makes everything outside the window [left_x, right_x) x [left_y, right_y) transparent.
// Only the alpha plane is touched; with no alpha plane the frame counts as fully opaque.
extern "C" __global__ void crop(
    const unsigned char* __restrict__ in_a, // only read when has_alpha is 1
    int has_alpha,
    unsigned char* __restrict__ out_a,
    int width,
    int height,
    int left_x,
    int left_y,
    int right_x,
    int right_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height) return; // out of bounds

    int x = i % width;
    int y = i / width;
    bool inside = x >= left_x && x < right_x && y >= left_y && y < right_y;
    out_a[i] = inside ? (has_alpha ? in_a[i] : 255) : 0;
}
