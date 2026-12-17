#include "hog_features.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect.hpp>

static std::string name_{"HOG"};
static std::string help_{
    "HOG descriptor. Parameters: size (64), stride (16), "
    "cell (8), block (16), bins (9)."
};

HOGFeatures::HOGFeatures() {
    type_ = FSIV_HOG;
}

const std::string &HOGFeatures::get_extractor_name() const {
    return name_;
}

const std::string &HOGFeatures::get_extractor_help() const {
    return help_;
}

cv::Mat HOGFeatures::extract_features(const cv::Mat &img) {

    int size = 64;
    int stride = 16;
    int cell = 8;
    int block = 16;
    int bins = 9;

    if (!params_.empty())
        size = static_cast<int>(params_[0]);

    if (params_.size() > 1)
        stride = static_cast<int>(params_[1]);

    if (params_.size() > 2)
        cell = static_cast<int>(params_[2]);

    if (params_.size() > 3)
        block = static_cast<int>(params_[3]);

    if (params_.size() > 4)
        bins = static_cast<int>(params_[4]);

    CV_Assert(size > 0 && stride > 0);
    CV_Assert(cell > 0 && block > 0 && bins > 0);
    CV_Assert(size >= block);
    CV_Assert(block % cell == 0);
    CV_Assert(stride % cell == 0);
    CV_Assert((size - block) % stride == 0);

    cv::Mat resized;

    cv::resize(img, resized, cv::Size(size, size));

    cv::HOGDescriptor hog(
        cv::Size(size, size),
        cv::Size(block, block),
        cv::Size(stride, stride),
        cv::Size(cell, cell),
        bins
    );

    std::vector<float> descriptors;

    hog.compute(resized, descriptors);

    cv::Mat features(descriptors, true);

    return features.reshape(1, 1);
}