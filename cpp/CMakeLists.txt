cmake_minimum_required(VERSION 3.12)
project(torch_on_angel)

set(CMAKE_CXX_STANDARD 17)

set(TORCH_HOME "$ENV{TORCH_HOME}" CACHE PATH "LibTorch installation prefix")
if(TORCH_HOME)
    list(INSERT CMAKE_PREFIX_PATH 0 "${TORCH_HOME}")
endif()

find_package(Torch REQUIRED)
# Propagate libtorch's CXX flags (most importantly -D_GLIBCXX_USE_CXX11_ABI)
# to every translation unit, otherwise libtorch_angel.so may be built against
# the opposite std::string ABI from the libtorch.so it is loaded with.
separate_arguments(ANGEL_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
add_compile_options(${ANGEL_TORCH_CXX_FLAGS})
if (TORCH_FOUND)
    if(Torch_VERSION VERSION_GREATER_EQUAL 1.4.0)
        add_definitions(-DLIBTORCH_VERSION_LATEST)
    endif()
    message("-- FOUND TORCH VERSION : ${Torch_VERSION}")
    if(Torch_VERSION VERSION_GREATER_EQUAL 1.13.1)
        add_definitions(-DLIBTORCH_VERSION_GREATER_1_13_1)
    endif()
endif (TORCH_FOUND)
find_package(JNI REQUIRED)

include_directories(${JAVA_INCLUDE_PATH})
include_directories(${JAVA_INCLUDE_PATH}/linux)
include_directories("include")
if(TORCH_HOME)
    include_directories(${TORCH_HOME}/include/torch/csrc/api/include)
    include_directories(${TORCH_HOME}/include)
else()
    # LibTorch was located through CMAKE_PREFIX_PATH: an unset TORCH_HOME would
    # otherwise add "/include" to the search path.
    include_directories(${TORCH_INCLUDE_DIRS})
endif()

# V2/V3 unsafe parameter pipeline imported from the internal implementation.
set(PYTORCH_HEADER
        include/angel/pytorch/model.h
        include/angel/pytorch/angel_torch.h
        include/angel/pytorch/angel_torch_v2.h
        include/angel/pytorch/parse_unsafe_param.h
        include/angel/commons.h
        include/angel/timer.h
        include/angel/map.h
        include/angel/native_mem_stats.h
        include/angel/pytorch/utils.h)

set(PYTORCH_SRC
        src/angel/pytorch/angel_torch.cc
        src/angel/pytorch/angel_torch_v2.cc
        src/angel/pytorch/angel_torch_ctr_v3.cc
        src/angel/pytorch/parse_unsafe_param.cc
        src/angel/pytorch/utils.cc
        src/angel/pytorch/model.cc
        src/angel/map.cc
        src/angel/native_mem_stats.cc)

option(ANGEL_WITH_SCATTER "Link torch-scatter operators required by graph models" ON)
set(TORCH_SCATTER_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/pytorch_scatter-2.1.2"
    CACHE PATH "torch-scatter source directory")
set(TORCH_SCATTER_LIBRARY "" CACHE FILEPATH "Prebuilt torch-scatter library matching LibTorch ABI")
if(ANGEL_WITH_SCATTER)
    if(TORCH_SCATTER_LIBRARY)
        if(NOT EXISTS "${TORCH_SCATTER_LIBRARY}")
            message(FATAL_ERROR "TORCH_SCATTER_LIBRARY does not exist: ${TORCH_SCATTER_LIBRARY}")
        endif()
        add_library(torchscatter SHARED IMPORTED)
        set_target_properties(torchscatter PROPERTIES IMPORTED_LOCATION "${TORCH_SCATTER_LIBRARY}")
    elseif(EXISTS "${TORCH_SCATTER_SOURCE_DIR}/CMakeLists.txt")
        add_subdirectory("${TORCH_SCATTER_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/torchscatter")
    else()
        message(FATAL_ERROR "Supply TORCH_SCATTER_SOURCE_DIR or TORCH_SCATTER_LIBRARY. Set ANGEL_WITH_SCATTER=OFF only for models not using scatter operators.")
    endif()
endif()
add_library(torch_angel SHARED ${PYTORCH_SRC} ${PYTORCH_HEADER})
target_link_libraries(torch_angel ${TORCH_LIBRARIES})
if(ANGEL_WITH_SCATTER)
    target_link_libraries(torch_angel -Wl,--no-as-needed torchscatter)
endif()

# ----------------------------------------------------------------------------
# Optional C++ unit tests for the imported V2/V3 unsafe parameter pipeline.
#   cmake -DBUILD_TESTS=ON -DTORCH_HOME=/path/to/libtorch -B build
#   cmake --build build --target test_parse_unsafe_param
#   ctest --test-dir build
# ----------------------------------------------------------------------------
option(BUILD_TESTS "Build C++ unit tests" OFF)
set(ANGEL_TEST_MKL_RUNTIME "" CACHE FILEPATH "Optional libmkl_rt.so matching the MKL libraries used by LibTorch")
set(ANGEL_TEST_NATIVE_PATH "" CACHE STRING "Optional isolated LD_LIBRARY_PATH for native tests (colon-separated)")
if (BUILD_TESTS AND TORCH_FOUND)
    enable_testing()
    add_executable(test_parse_unsafe_param test/test_parse_unsafe_param.cc)
    target_link_libraries(test_parse_unsafe_param torch_angel ${TORCH_LIBRARIES})
    set_target_properties(test_parse_unsafe_param PROPERTIES
            LINK_FLAGS "-Wl,--unresolved-symbols=ignore-in-shared-libs")
    add_test(NAME test_parse_unsafe_param COMMAND test_parse_unsafe_param)

    add_executable(test_v2v3_equivalence test/test_v2v3_equivalence.cc)
    target_link_libraries(test_v2v3_equivalence torch_angel ${TORCH_LIBRARIES} ${JNI_LIBRARIES})
    set_target_properties(test_v2v3_equivalence PROPERTIES
            LINK_FLAGS "-Wl,--unresolved-symbols=ignore-in-shared-libs")
    add_test(NAME test_v2v3_equivalence COMMAND test_v2v3_equivalence)

    set(_angel_test_environment)
    if(ANGEL_TEST_NATIVE_PATH)
        list(APPEND _angel_test_environment "LD_LIBRARY_PATH=${ANGEL_TEST_NATIVE_PATH}")
    endif()
    if(ANGEL_TEST_MKL_RUNTIME)
        if(NOT IS_ABSOLUTE "${ANGEL_TEST_MKL_RUNTIME}" OR NOT EXISTS "${ANGEL_TEST_MKL_RUNTIME}")
            message(FATAL_ERROR "ANGEL_TEST_MKL_RUNTIME must point to an existing absolute library path")
        endif()
        list(APPEND _angel_test_environment "LD_PRELOAD=${ANGEL_TEST_MKL_RUNTIME}" "KMP_INIT_AT_FORK=FALSE")
    endif()
    if(_angel_test_environment)
        set_tests_properties(test_parse_unsafe_param test_v2v3_equivalence PROPERTIES
                ENVIRONMENT "${_angel_test_environment}")
    endif()
endif ()
