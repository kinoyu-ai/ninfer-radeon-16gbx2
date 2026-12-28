cmake_minimum_required(VERSION 3.28)

option(NINFER_USE_ROCM "Build NInfer with AMD ROCm/HIP backend (RDNA2/RDNA3/RDNA4 16GBx2 Radeon GPUs)" ON)

if(NINFER_USE_ROCM)
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    # Default multi-arch fatbin covering 16GB Radeon GPUs:
    #   RDNA2: gfx1030 (RX 6800 / 6800 XT / 6900 XT / 6950 XT)
    #   RDNA3: gfx1100 (RX 7900 GRE / XT / XTX), gfx1101 (RX 7800 XT), gfx1102 (RX 7600 XT)
    #   RDNA4: gfx1200 (RX 9060 XT), gfx1201 (RX 9070 / 9070 XT)
    set(CMAKE_HIP_ARCHITECTURES "gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"
      CACHE STRING "ROCm/HIP GPU architectures to build (semicolon-separated)")
  endif()
  if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    set(_default_rocm_root "$ENV{ROCM_PATH}")
  else()
    set(_default_rocm_root "/opt/rocm")
  endif()
  set(NINFER_ROCM_ROOT "${_default_rocm_root}" CACHE PATH "ROCm SDK root directory (containing include/hip and lib/libamdhip64.so*)")
  set(NINFER_ROCM_DEVLIB "" CACHE PATH "Optional ROCm device bitcode directory (containing ocml.bc)")
  project(ninfer LANGUAGES C CXX)

  add_compile_definitions(
    NINFER_USE_ROCM=1
    NINFER_SM8X_COMPAT=1
    __HIP_PLATFORM_AMD__=1)
  if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx12")
    add_compile_definitions(NINFER_ROCM_RDNA4=1)
  endif()
else()
  # The current CUDA implementation supports Ampere sm_86 and early Ada sm_89.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures to build")
  endif()
  if(NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^(86|89)$")
    message(FATAL_ERROR
      "NInfer CUDA build supports CMAKE_CUDA_ARCHITECTURES=86 or 89; got "
      "'${CMAKE_CUDA_ARCHITECTURES}'")
  endif()
  project(ninfer LANGUAGES C CXX CUDA)

  if(CMAKE_CUDA_ARCHITECTURES MATCHES "^(86|89)$")
    add_compile_definitions(NINFER_SM8X_COMPAT=1)
  endif()
endif()

# --- Global settings ---------------------------------------------------------
option(NINFER_BUILD_APPS "Build the NInfer CLI and server" ON)
option(BUILD_TESTING "Build NInfer tests" OFF)
option(NINFER_BUILD_BENCHMARKS "Build NInfer benchmarks" OFF)
option(NINFER_ENABLE_HIPBLASLT "Use hipBLASLt/rocBLAS acceleration when available on ROCm" ON)
option(NINFER_ROCM_MUSE_ONLY "On ROCm, build only the Muse-Glimmer 1.5 target and its RDNA4 kernels (fast compile)" ON)
if(NINFER_USE_ROCM AND NINFER_ROCM_MUSE_ONLY)
  add_compile_definitions(NINFER_ROCM_MUSE_ONLY=1)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # clangd / IDE tooling

if(NINFER_USE_ROCM)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
else()
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()

if(MSVC)
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
  if(NOT NINFER_USE_ROCM)
    add_compile_options(
      $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:preprocessor>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
      $<$<COMPILE_LANGUAGE:C,CXX>:/Zc:__cplusplus>
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:__cplusplus>)
    add_link_options(/NODEFAULTLIB:LIBCMT)
  endif()
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS gpu_link=1)
  set(CMAKE_JOB_POOL_LINK gpu_link)
endif()

if(NOT NINFER_USE_ROCM)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    message(FATAL_ERROR
      "NInfer CUDA build requires CUDA 12.8 or newer; found CUDA compiler "
      "${CMAKE_CUDA_COMPILER_VERSION}")
  endif()
endif()

set(NINFER_BUILD_MEDIA_ACQUIRE OFF)
if(NINFER_BUILD_APPS OR BUILD_TESTING)
  set(NINFER_BUILD_MEDIA_ACQUIRE ON)
endif()

set(NINFER_BUILD_PROMPT_INPUT OFF)
if(NINFER_BUILD_APPS)
  set(NINFER_BUILD_PROMPT_INPUT ON)
endif()

set(NINFER_BUILD_SERVE OFF)
if(NINFER_BUILD_APPS OR BUILD_TESTING)
  set(NINFER_BUILD_SERVE ON)
endif()

if(NINFER_USE_ROCM)
  if(NOT NINFER_ROCM_DEVLIB)
    if(EXISTS "${NINFER_ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
      set(NINFER_ROCM_DEVLIB "${NINFER_ROCM_ROOT}/lib/llvm/amdgcn/bitcode")
    elseif(EXISTS "${NINFER_ROCM_ROOT}/amdgcn/bitcode")
      set(NINFER_ROCM_DEVLIB "${NINFER_ROCM_ROOT}/amdgcn/bitcode")
    endif()
  endif()

  find_library(NINFER_AMDHIP64_LIB
    NAMES amdhip64 libamdhip64.so.7 libamdhip64.so.6 libamdhip64.so
    PATHS "${NINFER_ROCM_ROOT}/lib" "${NINFER_ROCM_ROOT}/lib64"
    NO_DEFAULT_PATH)
  if(NOT NINFER_AMDHIP64_LIB)
    find_library(NINFER_AMDHIP64_LIB NAMES amdhip64 libamdhip64.so.7 libamdhip64.so.6)
  endif()
  if(NOT NINFER_AMDHIP64_LIB)
    message(FATAL_ERROR "Could not locate libamdhip64 under NINFER_ROCM_ROOT='${NINFER_ROCM_ROOT}'")
  endif()
  get_filename_component(NINFER_AMDHIP64_DIR "${NINFER_AMDHIP64_LIB}" DIRECTORY)
  message(STATUS "NInfer ROCm: root=${NINFER_ROCM_ROOT} archs='${CMAKE_HIP_ARCHITECTURES}' devlib=${NINFER_ROCM_DEVLIB} hip=${NINFER_AMDHIP64_LIB}")

  add_library(ninfer_hip_runtime INTERFACE)
  target_include_directories(ninfer_hip_runtime SYSTEM INTERFACE "${NINFER_ROCM_ROOT}/include")
  target_link_libraries(ninfer_hip_runtime INTERFACE "${NINFER_AMDHIP64_LIB}")
  target_link_options(ninfer_hip_runtime INTERFACE "-Wl,-rpath,${NINFER_AMDHIP64_DIR}")
  set(NINFER_GPU_RUNTIME_TARGET ninfer_hip_runtime)
  set(NINFER_CUDART_TARGET ninfer_hip_runtime)
  set(NINFER_ROCM_BLAS_TARGETS "")
else()
  find_package(CUDAToolkit REQUIRED)
  if(WIN32)
    set(NINFER_CUDART_TARGET CUDA::cudart_static)
  else()
    set(NINFER_CUDART_TARGET CUDA::cudart)
  endif()
  set(NINFER_GPU_RUNTIME_TARGET CUDA::cudart)
endif()

if(WIN32 OR DEFINED VCPKG_TARGET_TRIPLET)
  find_package(FFMPEG REQUIRED)
  add_library(ninfer_ffmpeg_dependencies INTERFACE)
  target_include_directories(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_INCLUDE_DIRS})
  target_link_directories(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARY_DIRS})
  target_link_libraries(ninfer_ffmpeg_dependencies INTERFACE ${FFMPEG_LIBRARIES})
  set(NINFER_FFMPEG_TARGET ninfer_ffmpeg_dependencies)
  if(NINFER_BUILD_MEDIA_ACQUIRE)
    find_package(CURL 7.85 REQUIRED)
    set(NINFER_CURL_TARGET CURL::libcurl)
  endif()
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FFMPEG REQUIRED IMPORTED_TARGET
    libavformat>=60 libavcodec>=60 libavutil>=58 libswscale>=7)
  set(NINFER_FFMPEG_TARGET PkgConfig::FFMPEG)
  if(NINFER_BUILD_MEDIA_ACQUIRE)
    pkg_check_modules(LIBCURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
    set(NINFER_CURL_TARGET PkgConfig::LIBCURL)
  endif()
endif()
find_package(Threads REQUIRED)

# --- Subdirectories ----------------------------------------------------------
add_subdirectory(src)
if(NINFER_BUILD_APPS)
  add_subdirectory(apps)
endif()
if(BUILD_TESTING)
  enable_testing()
  add_subdirectory(tests)
endif()
if(NINFER_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
