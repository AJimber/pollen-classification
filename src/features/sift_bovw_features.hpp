#pragma once

#include "features.hpp"
#include <opencv2/features2d.hpp>

class SIFTBoVWFeatures : public FeaturesExtractor {

public:
    SIFTBoVWFeatures();

    const std::string &get_extractor_name() const override;

    const std::string &get_extractor_help() const override;

    void train(const Dataset &dt) override;

    cv::Mat extract_features(const cv::Mat &img) override;

    bool save_model(cv::FileStorage &fs) const override;

    bool load_model(cv::FileStorage &fs) override;

private:
    cv::Mat vocabulary_;

    cv::Mat dense_sift(
        const cv::Mat &img,
        std::vector<cv::KeyPoint> &points
    ) const;
};
