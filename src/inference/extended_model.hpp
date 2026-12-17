#pragma once
#include "dataset.hpp"
#include <opencv2/core.hpp>
#include <string>

// Native inference for the single-file POLLEN1 model container.
cv::Mat fsiv_predict_extended(const Dataset& dataset, const std::string& model);
