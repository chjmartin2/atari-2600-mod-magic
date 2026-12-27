// Certify the upstream forward DTW walk using unrestricted prefix-cost lower bounds.
// This header is included inside search.cc's private namespace.
using BoundaryCallback = int (*)(const float*, const float*, int, int, double*);
using GuidedCallback = int (*)(const float*, const float*, int, int, double*, const int*);
constexpr int kRadii[] = {32, 128, 512};

// The previous recording can suggest a corridor. Its only effect is the order
// in which we try to prove the path. Every comparison gets its own bounds.
struct SearchReference {
    Spectrogram original;
    std::mutex mutex;
    std::vector<int> limits;
};

std::vector<int> Guide(int failed_row, int height, int wide_radius) {
    std::vector<int> limits(2*(height+1));
    for (int i=1; i<=height; ++i) {
        // Allow a full radius of history before the preceding recording's
        // first unproved step. Taper at one cell/row so both edges advance
        // monotonically by at most two cells. A different song path must
        // independently prove every step or use a wider unrestricted proof.
        const int radius=std::min(wide_radius,32+std::max(0,i-(failed_row-2*wide_radius)));
        limits[2*i]=std::max(1,i-radius);
        limits[2*i+1]=std::min(height,i+radius);
    }
    return limits;
}

bool CertifiedPath(const Spectrogram& a, const Spectrogram& b, int radius,
                   const double* bounds, Path& path, const int* limits=nullptr, int* failed_row=nullptr) {
    const int height = static_cast<int>(a.num_steps - 1);
    const int width = static_cast<int>(b.num_steps - 1);
    int stride = 2 * radius + 1;
    if (limits) {
        stride=0;
        for (int i=1; i<=height; ++i) stride=std::max(stride,limits[2*i+1]-limits[2*i]+1);
    }
    const auto infinity = std::numeric_limits<double>::max();
    const auto frame_cost = HWY_DYNAMIC_DISPATCH(delta_norm);
    struct Cost { double lower, upper; };
    std::vector<Cost> previous(width + 1, {infinity, infinity});
    std::vector<Cost> current(width + 1, {infinity, infinity});
    previous[0] = {0, 0};
    std::vector<uint8_t> directions(static_cast<size_t>(height) * stride, 3);
    for (int i = 1; i <= height; ++i) {
        const int first = limits ? limits[2*i] : std::max(1, i - radius);
        const int last = limits ? limits[2*i+1] : std::min(width, i + radius);
        if (first > last) return false;
        // The upper cost permits only paths contained in the corridor.
        // An outside predecessor's lower cost comes from the unrestricted GPU
        // grid. Monotonicity of min and addition brackets every true CPU cell.
        current[first - 1] = {first > 1 ? bounds[i] : infinity, infinity};
        if (limits && i>1) {
            const int previous_end = limits[2*(i-1)+1];
            for (int j=previous_end+1; j<=last; ++j) {
                previous[j]={bounds[(j-previous_end)*(height+1)+i-1],infinity};
            }
        } else if (!limits && last == i + radius) {
            previous[last] = {i > 1 ? bounds[(height + 1) + i - 1] : infinity, infinity};
        }
        for (int j = first; j <= last; ++j) {
            const Cost upper_left = previous[j - 1], up = previous[j], left = current[j - 1];
            const double cost = frame_cost(a, b, i, j);
            const double diagonal = 0.90394786214451761 * cost;
            const double lower = std::min(upper_left.lower + diagonal, std::min(up.lower, left.lower) + cost);
            const double upper = std::min(upper_left.upper + diagonal, std::min(up.upper, left.upper) + cost);
            uint8_t direction = 3;
            if (upper <= left.lower && upper <= up.lower) direction = 0;
            else if (left.upper < lower && left.upper <= up.lower) direction = 1;
            else if (up.upper < lower && up.upper < left.lower) direction = 2;
            directions[static_cast<size_t>(i - 1) * stride + j - first] = direction;
            current[j] = {lower, upper};
        }
        std::swap(previous, current);
    }
    path = {{0, 0}};
    int y = 0, x = 0;
    while (y < height && x < width) {
        const int first=limits ? limits[2*(y+1)] : std::max(1,y+1-radius);
        const int last=limits ? limits[2*(y+1)+1] : std::min(width,y+1+radius);
        const int column=x+1-first;
        if (column < 0 || x+1>last) {
            if(failed_row) *failed_row=y+1;
            return false;
        }
        const uint8_t direction = directions[static_cast<size_t>(y) * stride + column];
        if (direction == 3) {
            if(failed_row) *failed_row=y+1;
            return false;
        }
        if (direction != 2) ++y;
        if (direction != 1) ++x;
        path.emplace_back(y, x);
    }
    return true;
}
