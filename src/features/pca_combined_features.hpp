#pragma once

#include "features.hpp"
#include "combined_features.hpp"

class PCACombinedFeatures : public FeaturesExtractor {

public:

    PCACombinedFeatures();

    const std::string &get_extractor_name() const override;

    const std::string &get_extractor_help() const override;

    void train(const Dataset &dt) override;

    cv::Mat extract_features(const cv::Mat &img) override;

    bool save_model(cv::FileStorage &fs) const override;

    bool load_model(cv::FileStorage &fs) override;

private:

    cv::PCA pca_;

    CombinedFeatures combined_;
};