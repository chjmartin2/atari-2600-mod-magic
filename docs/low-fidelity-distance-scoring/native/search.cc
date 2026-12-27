// Compile the pinned upstream implementation in this translation unit so this
// memory layout uses its native SIMD frame cost, energy rescaling and NSIM.
#include "zimt/zimtohrli.cc"
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#define SEARCH_EXPORT __declspec(dllexport)
#else
#define SEARCH_EXPORT __attribute__((visibility("default")))
#endif

namespace zimtohrli {
namespace {
using Path = std::vector<std::pair<size_t, size_t>>;
constexpr size_t kTile = 128;
static_assert(kTile % 4 == 0);

// Upstream walks FORWARD from (0,0), selecting the smallest of three finished
// cumulative costs, in diagonal/down/right tie order. This differs from the
// conventional backwards DTW traceback. Once (i,j) is computed we have all
// three costs for (i-1,j-1) and can keep just that direction in two bits.
Path TiledDtw(const Spectrogram& a, const Spectrogram& b) {
    const size_t height = a.num_steps - 1;
    const size_t width = b.num_steps - 1;
    if (height == 0 || width == 0) return {{0, 0}};
    const size_t rows = (height + kTile - 1) / kTile;
    const size_t cols = (width + kTile - 1) / kTile;
    const size_t stride = (width + 3) / 4;
    if (height > std::numeric_limits<size_t>::max() / stride) throw std::bad_alloc{};
    std::vector<uint8_t> directions(height * stride);
    const auto inf = std::numeric_limits<double>::max();
    std::vector<double> upper(cols * (kTile + 1), inf);
    std::vector<double> left(rows * kTile, inf);
    upper[0] = 0;
    const auto frame_cost = HWY_DYNAMIC_DISPATCH(delta_norm);
    const int workers = static_cast<int>(std::max<size_t>(1, std::min<size_t>({
        std::min(rows, cols), 16, std::max(1u, std::thread::hardware_concurrency() / 2)})));
    // Tile boundaries are disjoint within a diagonal. The omp-for barrier
    // publishes their last row and column to the following diagonal.
    #pragma omp parallel num_threads(workers) if(workers > 1)
    {
        for (size_t diagonal = 0; diagonal < rows + cols - 1; ++diagonal) {
            const int first = static_cast<int>(diagonal < cols ? 0 : diagonal - cols + 1);
            const int last = static_cast<int>(std::min(diagonal, rows - 1));
            #pragma omp for schedule(static)
            for (int tile_row = first; tile_row <= last; ++tile_row) {
                const size_t top = static_cast<size_t>(tile_row) * kTile;
                const size_t tile_col = diagonal - static_cast<size_t>(tile_row);
                const size_t start = tile_col * kTile;
                const size_t row_count = std::min(height - top, kTile);
                const size_t col_count = std::min(width - start, kTile);
                double* previous = upper.data() + tile_col * (kTile + 1);
                double* edge = left.data() + top;
                for (size_t y = 0; y < row_count; ++y) {
                    double upper_left = previous[0];
                    double lower_left = edge[y];
                    previous[0] = lower_left;
                    uint8_t* packed = directions.data() + (top + y) * stride + start / 4;
                    uint8_t bits = 0;
                    for (size_t x = 0; x < col_count; ++x) {
                        const double upper_right = previous[x + 1];
                        const double cost = frame_cost(a, b, top + y + 1, start + x + 1);
                        // Arithmetic and rounding order match the original DTW.
                        constexpr double diagonal_weight = 0.90394786214451761;
                        const double value = std::min(upper_left + diagonal_weight * cost,
                                                      std::min(upper_right, lower_left) + cost);
                        const unsigned direction = value <= lower_left && value <= upper_right
                            ? 0 : (lower_left <= upper_right ? 1 : 2);
                        bits |= static_cast<uint8_t>(direction << (2 * (x % 4)));
                        if (x % 4 == 3 || x + 1 == col_count) {
                            *packed++ = bits;
                            bits = 0;
                        }
                        previous[x + 1] = value;
                        upper_left = upper_right;
                        lower_left = value;
                    }
                    edge[y] = lower_left;
                }
            }
        }
    }
    Path path{{0, 0}};
    size_t y = 0, x = 0;
    while (y < height && x < width) {
        const unsigned direction = (directions[y * stride + x / 4] >> (2 * (x % 4))) & 3;
        if (direction != 2) ++y;
        if (direction != 1) ++x;
        path.emplace_back(y, x);
    }
    return path;
}
#include "certified_path.h"

int Score(const void* handle, const float* samples, size_t length, float* distance,
          BoundaryCallback calculate_bounds, int* certified_radius, GuidedCallback guided=nullptr) noexcept {
    if (!handle || !samples || !length || !distance) return 1;
    try {
        const Zimtohrli metric{};
        auto& session=*static_cast<SearchReference*>(const_cast<void*>(handle));
        const auto& original = session.original;
        Spectrogram a(original.num_steps, original.num_dims);
        std::memcpy(a.values.get(), original.values.get(), a.size() * sizeof(float));
        auto b = metric.Analyze({samples, length});
        if (!a.num_steps || !b.num_steps) {
            *distance = 1;
            return 0;
        }
        Zimtohrli::RescaleToMatchEnergy(a, b);
        Path path;
        bool certified = false;
        int first_failure=0;
        if ((calculate_bounds || guided) && a.num_steps > 1 && a.num_steps == b.num_steps
            && a.num_steps <= static_cast<size_t>(std::numeric_limits<int>::max() / 128)) {
            const int height = static_cast<int>(a.num_steps - 1);
            std::vector<int> limits;
            if (guided) {
                std::lock_guard<std::mutex> lock(session.mutex);
                limits=session.limits;
            }
            std::vector<double> bounds((limits.empty()?6:9)*a.num_steps);
            const int status=guided ? guided(a.values.get(),b.values.get(),height,height,bounds.data(),
                                              limits.empty()?nullptr:limits.data()) :
                calculate_bounds(a.values.get(),b.values.get(),height,height,bounds.data());
            if (!status) {
                if (!limits.empty() && CertifiedPath(a,b,32,&bounds[6*a.num_steps],path,limits.data())) {
                    certified=true;
                    *certified_radius=-32;
                }
                for (size_t i = 0; !certified && i < 3; ++i) {
                    if (CertifiedPath(a, b, kRadii[i], &bounds[2 * i * a.num_steps], path,
                                      nullptr,i==0?&first_failure:nullptr)) {
                        *certified_radius = kRadii[i];
                        certified = true;
                        break;
                    }
                    // A late warp only needs a wide suffix. Ask for fresh,
                    // unrestricted exterior costs for this shape before
                    // paying for a wide CPU corridor over the whole song.
                    if (i==0 && guided && limits.empty() && first_failure>height/2) {
                        auto suffix=Guide(first_failure,height,kRadii[2]);
                        std::vector<double> extra(9*a.num_steps);
                        if (!guided(a.values.get(),b.values.get(),height,height,extra.data(),suffix.data())
                            && CertifiedPath(a,b,32,&extra[6*a.num_steps],path,suffix.data())) {
                            certified=true;
                            *certified_radius=-32;
                            std::lock_guard<std::mutex> lock(session.mutex);
                            if (session.limits.empty()) session.limits=std::move(suffix);
                        }
                    }
                }
            }
        }
        if (!certified) path = TiledDtw(a, b);
        if (guided && first_failure>0 && *certified_radius>32) {
            std::lock_guard<std::mutex> lock(session.mutex);
            if (session.limits.empty()) session.limits=Guide(first_failure,static_cast<int>(a.num_steps-1),*certified_radius);
        }
        *distance = 1 - NSIM(a, b, path, metric.nsim_step_window, metric.nsim_channel_window);
        return std::isfinite(*distance) ? 0 : 2;
    } catch (...) {
        return 3;
    }
}
}  // namespace

extern "C" SEARCH_EXPORT void* zim_search_reference(const float* samples, size_t length) noexcept {
    if (!samples || !length) return nullptr;
    try {
        return new SearchReference{Zimtohrli{}.Analyze({samples, length})};
    } catch (...) {
        return nullptr;
    }
}

extern "C" SEARCH_EXPORT void zim_search_release(void* handle) noexcept {
    delete static_cast<SearchReference*>(handle);
}

extern "C" SEARCH_EXPORT int zim_search_distance(const void* handle, const float* samples,
                                                 size_t length, float* distance) noexcept {
    return Score(handle, samples, length, distance, nullptr, nullptr);
}

extern "C" SEARCH_EXPORT int zim_search_distance_bounded(const void* handle, const float* samples,
        size_t length, float* distance, BoundaryCallback calculate_bounds, int* certified_radius) noexcept {
    if (!certified_radius) return 1;
    *certified_radius = 0;
    return Score(handle, samples, length, distance, calculate_bounds, certified_radius);
}

extern "C" SEARCH_EXPORT int zim_search_distance_guided(const void* handle, const float* samples,
        size_t length, float* distance, GuidedCallback callback, int* certified_radius) noexcept {
    if (!certified_radius || !callback) return 1;
    *certified_radius=0;
    return Score(handle,samples,length,distance,nullptr,certified_radius,callback);
}

extern "C" SEARCH_EXPORT void zim_search_cost_table(float* values) noexcept {
    for (uint32_t i = 0; i < 1u << 19; ++i) {
        uint32_t bits = i << 12;
        float magnitude;
        std::memcpy(&magnitude, &bits, sizeof(magnitude));
        const float value = std::isfinite(magnitude)
            ? static_cast<float>(std::pow(static_cast<double>(magnitude), static_cast<float>(0.32264042946823823))) : 0.0f;
        values[i] = std::nextafter(value, 0.0f);
    }
}
}  // namespace zimtohrli
