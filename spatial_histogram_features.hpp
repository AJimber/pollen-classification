#pragma once

#include "features.hpp"

class SpatialHistogramFeatures : public FeaturesExtractor {
public:
    SpatialHistogramFeatures();

    const std::string &get_extractor_name() const override;
    const std::string &get_extractor_help() const override;
    cv::Mat extract_features(const cv::Mat &img) override;
};