#include "combined_features.hpp"
#include "hog_features.hpp"
#include "lbp_features.hpp"
#include "gabor_features.hpp"

static std::string name_{"Combined HOG + LBP"};

static std::string help_{
    "Combined descriptor. Parameters: LBP weight (0.5), "
    "LBP grid (4), HOG size (128), HOG stride (8), "
    "coarse HOG weight (0), Gabor weight (0)."
};

CombinedFeatures::CombinedFeatures() {
    type_ = FSIV_COMBINED;
}

const std::string &CombinedFeatures::get_extractor_name() const {
    return name_;
}

const std::string &CombinedFeatures::get_extractor_help() const {
    return help_;
}

cv::Mat CombinedFeatures::extract_features(const cv::Mat &img) {

    float alpha = 0.5;
    float grid = 4;
    float size = 128;
    float stride = 8;
    float beta = 0;
    float gamma = 0;

    if (!params_.empty())
        alpha = params_[0];

    if (params_.size() > 1)
        grid = params_[1];

    if (params_.size() > 2)
        size = params_[2];

    if (params_.size() > 3)
        stride = params_[3];

    if (params_.size() > 4)
        beta = params_[4];

    if (params_.size() > 5)
        gamma = params_[5];

    CV_Assert(alpha >= 0 && beta >= 0 && gamma >= 0);

    HOGFeatures hog;
    LBPFeatures lbp;

    hog.set_params({size, stride});
    lbp.set_params({grid});

    cv::Mat hog_desc = hog.extract_features(img);
    cv::Mat lbp_desc = lbp.extract_features(img);

    cv::normalize(hog_desc, hog_desc, 1.0, 0.0, cv::NORM_L2);
    cv::normalize(lbp_desc, lbp_desc, 1.0, 0.0, cv::NORM_L2);

    lbp_desc *= alpha;

    cv::Mat features;

    cv::hconcat(hog_desc, lbp_desc, features);

    if (beta > 0) {

        HOGFeatures coarse;

        coarse.set_params({128, 16, 16, 32, 9});

        cv::Mat coarse_desc = coarse.extract_features(img);

        cv::normalize(coarse_desc, coarse_desc,
                      1.0, 0.0, cv::NORM_L2);

        coarse_desc *= beta;

        cv::Mat combined;

        cv::hconcat(features, coarse_desc, combined);

        features = combined;
    }

    if (gamma > 0) {

        GaborFeatures gabor;

        gabor.set_params({4, 8, 3});

        cv::Mat gabor_desc = gabor.extract_features(img);

        gabor_desc *= gamma;

        cv::Mat combined;

        cv::hconcat(features, gabor_desc, combined);

        features = combined;
    }

    return features;
}