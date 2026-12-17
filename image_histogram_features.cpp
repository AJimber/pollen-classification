/*
 * (C) 2022- FJMC fjmadrid@uco.es
 */
#include "image_histogram_features.hpp"
#include "features.hpp"
#include <opencv2/core/base.hpp>
#include <opencv2/imgproc.hpp>

static std::string name_{"Image Histogram Feature Extractor"};
static std::string help_{
    "  This extractor extracs the normalized image histogram.\n"
    "  Parameters: None.\n"};

const std::string &ImageHistogramFeatures::get_extractor_name() const {
  return name_;
}

const std::string &ImageHistogramFeatures::get_extractor_help() const {
  return help_;
}

ImageHistogramFeatures::ImageHistogramFeatures() {
  type_ = FSIV_IMAGE_HISTOGRAM;
}

ImageHistogramFeatures::~ImageHistogramFeatures() {}

cv::Mat ImageHistogramFeatures::extract_features(const cv::Mat &img) {
  CV_Assert(!img.empty());
  CV_Assert(img.channels() == 1);
  cv::Mat features;

  int channels[] = {0};
  int histSize[] = {256};
  float range[] = {0.0f, 256.0f};
  const float* ranges[] = {range};

  cv::calcHist(&img, 1, channels, cv::Mat(),
              features, 1, histSize, ranges);

  cv::normalize(features, features, 1.0, 0.0, cv::NORM_L1);

  features = features.reshape(1, 1);

  CV_Assert(features.rows == 1);
  CV_Assert(features.type() == CV_32FC1);
  return features;
}
