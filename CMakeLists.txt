cmake_minimum_required(VERSION 3.10)

project(pollen_clf VERSION 1.4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV REQUIRED)

option(WITH_OPENMP "Use OpenMP for parallel processing" OFF)

add_library(common_code STATIC
    src/common_code.hpp
    src/dataset/dataset.cpp
    src/classifiers/classifiers.cpp
    src/metrics/metrics.cpp
    src/inference/extended_model.cpp
    src/features/features.cpp
    src/features/image_histogram_features.cpp
    src/features/lbp_features.cpp
    src/features/hog_features.cpp
    src/features/spatial_histogram_features.cpp
    src/features/combined_features.cpp
    src/features/pca_combined_features.cpp
    src/features/gabor_features.cpp
    src/features/sift_bovw_features.cpp
    src/features/fisher_features.cpp
)

target_include_directories(common_code PUBLIC
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/src/features
    ${CMAKE_CURRENT_SOURCE_DIR}/src/classifiers
    ${CMAKE_CURRENT_SOURCE_DIR}/src/dataset
    ${CMAKE_CURRENT_SOURCE_DIR}/src/metrics
    ${CMAKE_CURRENT_SOURCE_DIR}/src/inference
)

target_link_libraries(common_code PUBLIC ${OpenCV_LIBS})

if(WITH_OPENMP)
    find_package(OpenMP REQUIRED)
    target_link_libraries(common_code PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(common_code PUBLIC USE_OPENMP)
endif()

foreach(app train_clf test_clf show_BAA500)
    add_executable(${app} apps/${app}.cpp)
    target_link_libraries(${app} PRIVATE common_code)
endforeach()

foreach(tool extract_rotated extract_augmented extract_rotated_model)
    add_executable(${tool} tools/${tool}.cpp)
    target_link_libraries(${tool} PRIVATE common_code)
endforeach()
