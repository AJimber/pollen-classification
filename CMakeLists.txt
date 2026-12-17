CMAKE_MINIMUM_REQUIRED(VERSION 3.10)
PROJECT(pollen_clf VERSION 1.4 LANGUAGES CXX)
ENABLE_LANGUAGE(CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 17)

FIND_PACKAGE(OpenCV REQUIRED)
LINK_LIBRARIES(${OpenCV_LIBS})
include_directories("${OpenCV_INCLUDE_DIRS}")

set(WITH_OPENMP OFF CACHE BOOL "Use openmp for pararell processing.")

if(WITH_OPENMP)
  find_package(OpenMP REQUIRED)

  if(OPENMP_FOUND)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    add_definitions(-DUSE_OPENMP)
  endif(OPENMP_FOUND)
endif(WITH_OPENMP)

add_library(common_code STATIC common_code.hpp
  extended_model.hpp extended_model.cpp
  dataset.cpp dataset.hpp
  classifiers.cpp classifiers.hpp
  metrics.cpp metrics.hpp
  features.cpp features.hpp
  image_histogram_features.hpp image_histogram_features.cpp

  # Add your feature extractors modules here
  lbp_features.hpp lbp_features.cpp
  hog_features.hpp hog_features.cpp
  spatial_histogram_features.hpp spatial_histogram_features.cpp
  combined_features.hpp combined_features.cpp
  pca_combined_features.hpp pca_combined_features.cpp
  gabor_features.hpp gabor_features.cpp
  sift_bovw_features.hpp sift_bovw_features.cpp
  fisher_features.hpp fisher_features.cpp
  )


add_executable(show_BAA500 show_BAA500.cpp)
target_link_libraries(show_BAA500 common_code)

add_executable(train_clf train_clf.cpp)
target_link_libraries(train_clf common_code)

add_executable(test_clf test_clf.cpp)
target_link_libraries(test_clf common_code)

add_executable(extract_rotated extract_rotated.cpp)
target_link_libraries(extract_rotated common_code)

add_executable(extract_augmented extract_augmented.cpp)
target_link_libraries(extract_augmented common_code)


add_executable(extract_rotated_model extract_rotated_model.cpp)
target_link_libraries(extract_rotated_model common_code)
