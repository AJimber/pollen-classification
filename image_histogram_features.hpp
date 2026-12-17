/*
 * (C) 2022- FJMC fjmadrid@uco.es
 */
#pragma once

#include "features.hpp"

class ImageHistogramFeatures : public FeaturesExtractor {
public:
  /**
   * @brief Create and set the default parameters.
   */
  ImageHistogramFeatures();
  ~ImageHistogramFeatures();

  virtual const std::string &get_extractor_name() const override;
  virtual const std::string &get_extractor_help() const override;
  virtual cv::Mat extract_features(const cv::Mat &img) override;

  // This extractor does not need override these methods:
  // virtual void train(const cv::Mat& samples) override;
  // virtual bool save_model(cv::FileStorage& fs) const override;
  // virtual bool load_model(cv::FileStorage& fs) override;
};
