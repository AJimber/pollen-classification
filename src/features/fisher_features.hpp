#pragma once

#include "features.hpp"
#include <opencv2/features2d.hpp>
#include <opencv2/ml.hpp>

class FisherFeatures : public FeaturesExtractor {

public:
    FisherFeatures();

    const std::string &get_extractor_name() const override;
    const std::string &get_extractor_help() const override;

    void train(const Dataset &dt) override;

    cv::Mat extract_features(const cv::Mat &img) override;

    bool save_model(cv::FileStorage &fs) const override;
    bool load_model(cv::FileStorage &fs) override;

private:
    cv::PCA pca_;

    cv::Mat means_;
    cv::Mat variances_;
    cv::Mat weights_;

    cv::Mat dense_sift(const cv::Mat &img) const;
};
