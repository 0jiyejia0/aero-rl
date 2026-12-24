cmake_minimum_required(VERSION 3.20)

project(aero_rl VERSION 0.9.1 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
endif()

option(ENABLE_CUDA "Enable CUDA backend" OFF)
option(ENABLE_OPENMP "Enable OpenMP parallelization for CPU backend" ON)
option(BUILD_PYTHON_BINDINGS "Build pybind11 Python extension module" OFF)

include(CTest)

add_library(aero_rl_core STATIC
    src/core/factory.cpp
    src/core/cpu/d2q9/batched_solver.cpp
    src/core/cpu/d2q9/forces.cpp
    src/core/cpu/d2q9/solver.cpp
    src/core/cpu/d2q9/step_fused.cpp
    src/core/cpu/d2q9/step_grad.cpp
    src/core/cpu/d3q19/forces.cpp
    src/core/cpu/d3q19/solver.cpp
    src/core/cpu/d3q19/step_fused.cpp
    src/core/cpu/d3q19/step_grad.cpp
)

target_compile_features(aero_rl_core PUBLIC cxx_std_23)
set_target_properties(aero_rl_core PROPERTIES
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(aero_rl_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

if(MSVC)
    target_compile_options(aero_rl_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
    target_compile_options(aero_rl_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>
    )
endif()

if(ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(aero_rl_core PUBLIC OpenMP::OpenMP_CXX)
    endif()
endif()

if(ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "Target CUDA GPU architectures")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    target_sources(aero_rl_core PRIVATE
        src/core/cuda/d2q9/batched_curved.cu
        src/core/cuda/d2q9/batched_fused_step.cu
        src/core/cuda/d2q9/batched_grad_collide.cu
        src/core/cuda/d2q9/batched_kernels.cu
        src/core/cuda/d2q9/batched_outlet.cu
        src/core/cuda/d2q9/batched_reductions.cu
        src/core/cuda/d2q9/batched_solver.cpp
        src/core/cuda/d2q9/batched_solver_state.cpp
        src/core/cuda/d2q9/boundaries.cu
        src/core/cuda/d2q9/curved.cu
        src/core/cuda/d2q9/fused_step.cu
        src/core/cuda/d2q9/grad_collide.cu
        src/core/cuda/d2q9/kernels.cu
        src/core/cuda/d2q9/outlet.cu
        src/core/cuda/d2q9/reductions.cu
        src/core/cuda/d2q9/solver.cpp
        src/core/cuda/d3q19/boundaries.cu
        src/core/cuda/d3q19/curved.cu
        src/core/cuda/d3q19/fused_step.cu
        src/core/cuda/d3q19/grad_collide.cu
        src/core/cuda/d3q19/kernels.cu
        src/core/cuda/d3q19/outlet.cu
        src/core/cuda/d3q19/reductions.cu
        src/core/cuda/d3q19/solver.cpp
    )
    target_compile_features(aero_rl_core PRIVATE cuda_std_20)
    set_target_properties(aero_rl_core PROPERTIES
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF
    )
    target_compile_definitions(aero_rl_core PUBLIC AERO_RL_ENABLE_CUDA)
    target_link_libraries(aero_rl_core PUBLIC CUDA::cudart_static)
endif()

if(BUILD_PYTHON_BINDINGS)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        # Fallback for scikit-build editable rebuilds after pip build-isolation cleanup.
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
            OUTPUT_VARIABLE _pybind11_cmake_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _pybind11_rc
        )
        if(_pybind11_rc EQUAL 0 AND EXISTS "${_pybind11_cmake_dir}")
            set(pybind11_DIR "${_pybind11_cmake_dir}" CACHE PATH "pybind11 CMake config dir" FORCE)
        endif()
        find_package(pybind11 CONFIG REQUIRED)
    endif()

    pybind11_add_module(_core MODULE src/bindings/module.cpp)
    target_link_libraries(_core PRIVATE aero_rl_core)
    target_compile_features(_core PRIVATE cxx_std_23)
    set_target_properties(_core PROPERTIES
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    if(MSVC)
        target_compile_options(_core PRIVATE /W4)
    else()
        target_compile_options(_core PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    install(TARGETS _core DESTINATION aero_rl)
endif()

if(BUILD_TESTING)
    add_subdirectory(tests/cpp)
endif()
