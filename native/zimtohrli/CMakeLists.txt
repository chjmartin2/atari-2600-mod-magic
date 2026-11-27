cmake_minimum_required(VERSION 3.22)
project(atari_zimtohrli LANGUAGES CXX)

# Fetch only the metric core and its pinned SIMD dependency.
include(FetchContent)
FetchContent_Declare(zimtohrli
    GIT_REPOSITORY https://github.com/google/zimtohrli.git
    GIT_TAG bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94
    GIT_SUBMODULES third_party/highway
    SOURCE_SUBDIR cpp/zimt)
FetchContent_MakeAvailable(zimtohrli)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

set(HWY_ENABLE_TESTS OFF CACHE BOOL "")
set(HWY_ENABLE_EXAMPLES OFF CACHE BOOL "")
set(HWY_ENABLE_CONTRIB OFF CACHE BOOL "")
set(HWY_ENABLE_INSTALL OFF CACHE BOOL "")
set(HWY_FORCE_STATIC_LIBS ON CACHE BOOL "")
add_subdirectory("${zimtohrli_SOURCE_DIR}/third_party/highway" highway EXCLUDE_FROM_ALL)
add_library(atari_zimtohrli SHARED
    score.cc
    "${zimtohrli_SOURCE_DIR}/cpp/zimt/zimtohrli.cc")
target_compile_features(atari_zimtohrli PRIVATE cxx_std_17)
set_target_properties(atari_zimtohrli PROPERTIES OUTPUT_NAME zimtohrli PREFIX "")
target_include_directories(atari_zimtohrli PRIVATE "${zimtohrli_SOURCE_DIR}/cpp")
target_link_libraries(atari_zimtohrli PRIVATE hwy)
if(MSVC)
    target_compile_definitions(atari_zimtohrli PRIVATE _USE_MATH_DEFINES)
endif()

# Optional companion for repeated, full-song standard DTW comparisons.
add_library(atari_zimtohrli_search SHARED search.cc)
target_compile_features(atari_zimtohrli_search PRIVATE cxx_std_17)
set_target_properties(atari_zimtohrli_search PROPERTIES OUTPUT_NAME zimtohrli_certified PREFIX "")
target_include_directories(atari_zimtohrli_search PRIVATE "${zimtohrli_SOURCE_DIR}/cpp")
target_link_libraries(atari_zimtohrli_search PRIVATE hwy)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    target_link_libraries(atari_zimtohrli_search PRIVATE OpenMP::OpenMP_CXX)
endif()
if(MSVC)
    target_compile_definitions(atari_zimtohrli_search PRIVATE _USE_MATH_DEFINES)
endif()

# The scalar DTW recurrences in the stock scorer, certificate and GPU bounds
# use separate binary64 multiply and add. Highway's explicit SIMD MulAdd
# operations inside the upstream analyzer are unaffected.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT MSVC)
    target_compile_options(atari_zimtohrli PRIVATE -ffp-contract=off)
    target_compile_options(atari_zimtohrli_search PRIVATE -ffp-contract=off)
endif()
