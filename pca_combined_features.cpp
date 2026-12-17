#include "pca_combined_features.hpp"

#include <algorithm>
#include <random>
#include <numeric>

static std::string name_{"PCA Combined HOG + LBP + optional Gabor"};

static std::string help_{
    "PCA combined descriptor. Parameters: components (1024), "
    "LBP weight (0.5), PCA training samples (6000), Gabor weight (0.0)."
};

PCACombinedFeatures::PCACombinedFeatures() {
    type_ = FSIV_PCA_COMBINED;
}

const std::string &PCACombinedFeatures::get_extractor_name() const {
    return name_;
}

const std::string &PCACombinedFeatures::get_extractor_help() const {
    return help_;
}

void PCACombinedFeatures::train(const Dataset &dt) {

    int components = 1024;
    float alpha = 0.5;
    int samples = 6000;

    if (!params_.empty())
        components = static_cast<int>(params_[0]);

    if (params_.size() > 1)
        alpha = params_[1];

    if (params_.size() > 2)
        samples = static_cast<int>(params_[2]);

    samples = std::min(samples, static_cast<int>(dt.size()));

    CV_Assert(components > 0);
    CV_Assert(samples > components);
    CV_Assert(alpha >= 0);

    float gabor = 0.0;

    if (params_.size() > 3)
        gabor = params_[3];

    CV_Assert(gabor >= 0);

    combined_.set_params({
        alpha, 4, 128, 8, 0, gabor
    });

    std::vector<size_t> indices(dt.size());

    std::iota(indices.begin(), indices.end(), 0);

    std::mt19937 rng(1);

    std::shuffle(indices.begin(), indices.end(), rng);

    cv::Mat first = combined_.extract_features(
        dt.get_sample(indices[0])
    );

    CV_Assert(components <= first.cols);

    cv::Mat X(samples, first.cols, CV_32F);

    first.copyTo(X.row(0));

    for (int i = 1; i < samples; i++) {

        cv::Mat features = combined_.extract_features(
            dt.get_sample(indices[i])
        );

        features.copyTo(X.row(i));
    }

    pca_ = cv::PCA(
        X,
        cv::Mat(),
        cv::PCA::DATA_AS_ROW,
        components
    );
}

cv::Mat PCACombinedFeatures::extract_features(
    const cv::Mat &img
) {

    CV_Assert(!pca_.eigenvectors.empty());

    cv::Mat features = combined_.extract_features(img);

    return pca_.project(features);
}

bool PCACombinedFeatures::save_model(
    cv::FileStorage &fs
) const {

    if (!FeaturesExtractor::save_model(fs))
        return false;

    fs << "fsiv_pca_mean" << pca_.mean;

    fs << "fsiv_pca_eigenvectors" << pca_.eigenvectors;

    fs << "fsiv_pca_eigenvalues" << pca_.eigenvalues;

    return true;
}

bool PCACombinedFeatures::load_model(
    cv::FileStorage &fs
) {

    if (!FeaturesExtractor::load_model(fs))
        return false;

    fs["fsiv_pca_mean"] >> pca_.mean;

    fs["fsiv_pca_eigenvectors"] >> pca_.eigenvectors;

    fs["fsiv_pca_eigenvalues"] >> pca_.eigenvalues;

    float alpha = 0.5;

    if (params_.size() > 1)
        alpha = params_[1];

    float gabor = 0.0;

    if (params_.size() > 3)
        gabor = params_[3];

    CV_Assert(gabor >= 0);

    combined_.set_params({
        alpha, 4, 128, 8, 0, gabor
    });

    return !pca_.mean.empty() &&
           !pca_.eigenvectors.empty() &&
           !pca_.eigenvalues.empty();
}