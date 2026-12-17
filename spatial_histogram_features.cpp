#include "spatial_histogram_features.hpp"
#include <opencv2/imgproc.hpp>

static std::string name_{"Spatial Histogram"};
static std::string help_{"Spatial histogram. Parameters: None."};

SpatialHistogramFeatures::SpatialHistogramFeatures() {
    type_ = FSIV_SPATIAL_HISTOGRAM;
}

const std::string &
SpatialHistogramFeatures::get_extractor_name() const {
    return name_;
}

const std::string &
SpatialHistogramFeatures::get_extractor_help() const {
    return help_;
}

cv::Mat SpatialHistogramFeatures::extract_features(
    const cv::Mat &img) {

    cv::Mat features;

    int rows = img.rows / 4;
    int cols = img.cols / 4;

    int channels[] = {0};
    int histSize[] = {32};
    float range[] = {0, 256};
    const float *ranges[] = {range};

    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {

            cv::Mat region = img(cv::Rect(
                j * cols, i * rows, cols, rows));

            cv::Mat hist;

            cv::calcHist(&region, 1, channels, cv::Mat(),
                         hist, 1, histSize, ranges);

            cv::normalize(hist, hist, 1.0, 0.0,
                          cv::NORM_L1);

            features.push_back(hist);
        }
    }

    return features.reshape(1, 1);
}