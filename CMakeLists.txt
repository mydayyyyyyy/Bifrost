cmake_minimum_required(VERSION 3.18)
project(Bifrost VERSION 0.5.7 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(USE_ONNXRUNTIME "Enable ONNX Runtime backend for LCZero/Ceres networks" ON)
option(USE_DIRECTML "Enable DirectML Execution Provider (Windows AMD/NVIDIA/Intel GPU)" ON)
option(USE_CUDA "Enable CUDA Execution Provider" OFF)
option(USE_SF_NNUE "Enable official Stockfish NNUE & Syzygy TB in Bifrost" ON)

set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/libs/onnxruntime-dml" CACHE PATH "Path to ONNX Runtime root (include/ and lib/)")
set(SF_NNUE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/libs/stockfish-nnue/src" CACHE PATH "Path to official Stockfish NNUE src directory")

set(BIFROST_HAVE_SF_NNUE OFF)
if(USE_SF_NNUE)
    if(EXISTS "${SF_NNUE_ROOT}/nnue/network.cpp")
        set(SF_SOURCES
            "${SF_NNUE_ROOT}/bitboard.cpp"
            "${SF_NNUE_ROOT}/position.cpp"
            "${SF_NNUE_ROOT}/movegen.cpp"
            "${SF_NNUE_ROOT}/misc.cpp"
            "${SF_NNUE_ROOT}/evaluate.cpp"
            "${SF_NNUE_ROOT}/ucioption.cpp"
            "${SF_NNUE_ROOT}/syzygy/tbprobe.cpp"
            "${SF_NNUE_ROOT}/nnue/network.cpp"
            "${SF_NNUE_ROOT}/nnue/nnue_accumulator.cpp"
            "${SF_NNUE_ROOT}/nnue/nnue_misc.cpp"
            "${SF_NNUE_ROOT}/nnue/features/half_ka_v2_hm.cpp"
            "${SF_NNUE_ROOT}/nnue/features/full_threats.cpp"
            "${SF_NNUE_ROOT}/nnue/features/pp_3wide.cpp"
        )
        foreach(EXTRA_SF attacks.cpp memory.cpp)
            if(EXISTS "${SF_NNUE_ROOT}/${EXTRA_SF}")
                list(APPEND SF_SOURCES "${SF_NNUE_ROOT}/${EXTRA_SF}")
            endif()
        endforeach()

        add_library(sf_nnue STATIC ${SF_SOURCES})
        target_include_directories(sf_nnue PUBLIC "${SF_NNUE_ROOT}")
        target_compile_definitions(sf_nnue PUBLIC
            NNUE_EMBEDDING_OFF
            USE_AVX2
            USE_SSE41
            USE_SSSE3
            USE_SSE2
            USE_PEXT
            USE_POPCNT
            IS_64BIT
            NDEBUG
        )
        if(MSVC)
            target_compile_options(sf_nnue PRIVATE /O2 /W0 /EHsc /arch:AVX2 /permissive- /DNOMINMAX)
        else()
            target_compile_options(sf_nnue PRIVATE -O3 -w -pthread -march=x86-64-v3 -mbmi2 -mavx2 -msse4.1 -mssse3 -msse2 -mpopcnt)
        endif()
        set(BIFROST_HAVE_SF_NNUE ON)
        message(STATUS "Bifrost: Official Stockfish NNUE + Syzygy TB ENABLED (${SF_NNUE_ROOT})")
    else()
        message(WARNING "Stockfish NNUE sources not found in ${SF_NNUE_ROOT}. Run .\\setup_libs.ps1 first! Building with PeSTO fallback.")
    endif()
endif()

add_executable(bifrost_v0.5.7
    src/main.cpp
    src/board.cpp
    src/ceres_encoder.cpp
    src/evaluator.cpp
    src/sf_nnue_bridge.cpp
    src/cpu_scout.cpp
    src/mcgs.cpp
    src/pgn_book.cpp
    src/lichess_rating.cpp
    src/logger.cpp
)

target_include_directories(bifrost_v0.5.7 PRIVATE include)

if(MSVC)
    target_compile_options(bifrost_v0.5.7 PRIVATE /O2 /W3 /EHsc /arch:AVX2 /permissive- /DNOMINMAX)
else()
    target_compile_options(bifrost_v0.5.7 PRIVATE -O3 -Wall -Wextra -Werror -Wno-unknown-pragmas -pthread -march=x86-64-v3)
    target_link_libraries(bifrost_v0.5.7 PRIVATE pthread)
endif()

if(WIN32)
    target_link_libraries(bifrost_v0.5.7 PRIVATE winhttp)
endif()

if(BIFROST_HAVE_SF_NNUE)
    target_compile_definitions(bifrost_v0.5.7 PRIVATE BIFROST_USE_SF_NNUE)
    target_link_libraries(bifrost_v0.5.7 PRIVATE sf_nnue)
endif()

if(USE_ONNXRUNTIME)
    if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
        message(FATAL_ERROR "ONNX Runtime headers not found in ${ONNXRUNTIME_ROOT}/include. Run .\\setup_libs.ps1 first or set -DONNXRUNTIME_ROOT=...")
    endif()
    target_compile_definitions(bifrost_v0.5.7 PRIVATE BIFROST_USE_ONNXRUNTIME)
    target_include_directories(bifrost_v0.5.7 PRIVATE "${ONNXRUNTIME_ROOT}/include")
    find_library(ONNXRUNTIME_LIB NAMES onnxruntime HINTS "${ONNXRUNTIME_ROOT}/lib" REQUIRED)
    target_link_libraries(bifrost_v0.5.7 PRIVATE "${ONNXRUNTIME_LIB}")

    if(USE_DIRECTML)
        target_compile_definitions(bifrost_v0.5.7 PRIVATE BIFROST_USE_DIRECTML)
        find_library(DIRECTML_LIB NAMES DirectML HINTS "${ONNXRUNTIME_ROOT}/lib")
        if(DIRECTML_LIB)
            target_link_libraries(bifrost_v0.5.7 PRIVATE "${DIRECTML_LIB}")
        endif()
    endif()

    if(USE_CUDA)
        target_compile_definitions(bifrost_v0.5.7 PRIVATE BIFROST_USE_CUDA)
    endif()

    if(WIN32)
        file(GLOB ORT_DLLS "${ONNXRUNTIME_ROOT}/lib/*.dll")
        foreach(DLL_FILE ${ORT_DLLS})
            add_custom_command(TARGET bifrost_v0.5.7 POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${DLL_FILE}" "$<TARGET_FILE_DIR:bifrost_v0.5.7>")
        endforeach()
    endif()
endif()


add_executable(bifrost_regression
    tests/regression_057.cpp
    src/board.cpp
    src/ceres_encoder.cpp
    src/evaluator.cpp
    src/sf_nnue_bridge.cpp
    src/cpu_scout.cpp
    src/mcgs.cpp
    src/pgn_book.cpp
    src/lichess_rating.cpp
    src/logger.cpp
)
target_include_directories(bifrost_regression PRIVATE include)
if(MSVC)
    target_compile_options(bifrost_regression PRIVATE /O2 /W3 /EHsc /arch:AVX2 /permissive- /DNOMINMAX)
else()
    target_compile_options(bifrost_regression PRIVATE -O3 -Wall -Wextra -Werror -Wno-unknown-pragmas -pthread -march=x86-64-v3)
    target_link_libraries(bifrost_regression PRIVATE pthread)
endif()
if(WIN32)
    target_link_libraries(bifrost_regression PRIVATE winhttp)
endif()
