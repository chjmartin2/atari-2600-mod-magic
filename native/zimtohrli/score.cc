#include <algorithm>
#include <cmath>
#include <cstddef>
#include "zimt/zimtohrli.h"

#if defined(_WIN32)
#define SCORE_EXPORT __declspec(dllexport)
#else
#define SCORE_EXPORT __attribute__((visibility("default")))
#endif

namespace {
bool valid_samples(const float* samples, std::size_t length) {
    return samples && length && std::all_of(samples, samples + length,
        [](float sample) { return std::isfinite(sample); });
}

int score(
    const float* reference, std::size_t reference_samples,
    const float* candidate, std::size_t candidate_samples,
    float* result, bool use_dtw) noexcept {
    if (!result || (!use_dtw && reference_samples != candidate_samples) ||
        !valid_samples(reference, reference_samples) ||
        !valid_samples(candidate, candidate_samples)) {
        return 1;
    }
    try {
        const zimtohrli::Zimtohrli metric{};
        auto a = metric.Analyze({reference, reference_samples});
        auto b = metric.Analyze({candidate, candidate_samples});
        *result = use_dtw ? metric.Distance(a, b) : metric.DistanceWithoutDtw(a, b);
        return std::isfinite(*result) ? 0 : 2;
    } catch (...) {
        return 3;
    }
}
}

// Inputs are contiguous mono float PCM at 48 kHz. The default metric uses DTW.
extern "C" SCORE_EXPORT int zimtohrli_distance(
    const float* reference, std::size_t reference_samples,
    const float* candidate, std::size_t candidate_samples,
    float* result) noexcept {
    return score(reference, reference_samples, candidate, candidate_samples, result, true);
}

// Use upstream's pre-aligned comparison for sample-synchronous, equal-length renders.
extern "C" SCORE_EXPORT int zimtohrli_aligned_distance(
    const float* reference, std::size_t reference_samples,
    const float* candidate, std::size_t candidate_samples,
    float* result) noexcept {
    return score(reference, reference_samples, candidate, candidate_samples, result, false);
}
