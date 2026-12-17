/*
 * (C) 2022- FJMC fjmadrid@uco.es
 */
#include "features.hpp"
#include <exception>
#include <fstream>
#include <iostream>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "image_histogram_features.hpp"

// #include "xxxxxx.hpp"
#include "lbp_features.hpp"
#include "hog_features.hpp"
#include "spatial_histogram_features.hpp"
#include "combined_features.hpp"
#include "pca_combined_features.hpp"
#include "gabor_features.hpp"
#include "sift_bovw_features.hpp"
#include "fisher_features.hpp"
// Remember: update CMakeLists.txt with the new files.

FeaturesExtractor::FEATURE_IDS FeaturesExtractor::get_extractor_type() const {
  return type_;
}

cv::Ptr<FeaturesExtractor> FeaturesExtractor::create(FEATURE_IDS id) {
  cv::Ptr<FeaturesExtractor> extractor;
  switch (id) {
  case FSIV_IMAGE_HISTOGRAM: {
    extractor = cv::makePtr<ImageHistogramFeatures>();
    break;
  }

    // case FSIV_XXXXX: {
    //    extractor = cv::makePtr<FeatureExtractor>(new XXXXX());
    //    break;
    // }
  case FSIV_FISHER: {
    extractor = cv::makePtr<FisherFeatures>();
    break;
  }

  case FSIV_SIFT_BOVW: {
    extractor = cv::makePtr<SIFTBoVWFeatures>();
    break;
  }

  case FSIV_GABOR: {
    extractor = cv::makePtr<GaborFeatures>();
    break;
  }

  case FSIV_PCA_COMBINED: {
    extractor = cv::makePtr<PCACombinedFeatures>();
    break;
  }

    case FSIV_LBP: {
      extractor = cv::makePtr<LBPFeatures>();
      break;
  }

  case FSIV_HOG: {
      extractor = cv::makePtr<HOGFeatures>();
      break;
  }

  case FSIV_SPATIAL_HISTOGRAM: {
      extractor = cv::makePtr<SpatialHistogramFeatures>();
      break;
  }

  case FSIV_COMBINED: {
      extractor = cv::makePtr<CombinedFeatures>();
      break;
  }
    
  default: {
    throw std::runtime_error("Error: unknown feature id: " +
                             std::to_string(int(id)));
    break;
  }
  }
  CV_Assert(extractor != nullptr);
  extractor->type_ = id;
  return extractor;
}

std::tuple<cv::Mat, cv::Mat>
fsiv_extract_features(const Dataset &dt,
                      cv::Ptr<FeaturesExtractor> &extractor) {
  CV_Assert(dt.size() > 0);

  // Process the first image to get the features dimension.
  cv::Mat feature = extractor->extract_features(dt.get_sample(0));

  // Allocate memory.
  cv::Mat X(dt.size(), feature.cols, CV_32F);
  cv::Mat y(dt.size(), 1, CV_32S);
  feature.copyTo(X.row(0));
  y.at<int>(0, 0) = dt.get_label(0);

  // Process the rest of dt.
#ifdef USE_OPENMP
#pragma omp parallel for
#endif
  for (size_t i = 1; i < dt.size(); ++i) {
    cv::Mat sample;
    int label;
    std::tie(sample, label) = dt[i];
    extractor->extract_features(sample).copyTo(X.row(i));
    y.at<int>(int(i), 0) = label;
  }
  return std::make_tuple(X, y);
}

void FeaturesExtractor::set_params(const std::vector<float> &new_p) {
  if (new_p.size() != 0)
    params_ = new_p;
}

const std::vector<float> &FeaturesExtractor::get_params() const {
  return params_;
}

void FeaturesExtractor::train(const Dataset &dt) {
  // do nothing.
  // Override this method in your class if it is needed.
  return;
}

bool FeaturesExtractor::save_model(cv::FileStorage &fs) const {
  CV_Assert(fs.isOpened());
  fs << "fsiv_feature_id" << int(type_);
  fs << "fsiv_feature_params" << params_;
  return true;
}

bool FeaturesExtractor::load_model(cv::FileStorage &fs) {
  CV_Assert(fs.isOpened());
  auto node = fs["fsiv_feature_id"];
  if (node.empty() || !node.isInt())
    throw std::runtime_error("Could not load the 'fsiv_feature_id' "
                             "label from file.");
  int loaded_type;
  node >> loaded_type;
  if (loaded_type != int(type_))
    throw std::runtime_error("Trainned model for a different "
                             "feature extractor.");
  node = fs["fsiv_feature_params"];
  if (node.empty())
    throw std::runtime_error("Could not load the 'fsiv_feature_params' "
                             "label from file.");
  node >> params_;
  return true;
}

cv::Ptr<FeaturesExtractor> FeaturesExtractor::load(cv::FileStorage &fs) {
  CV_Assert(fs.isOpened());
  cv::Ptr<FeaturesExtractor> extr = nullptr;
  auto node = fs["fsiv_feature_id"];
  if (node.empty() || !node.isInt())
    throw std::runtime_error("Could not load the 'fsiv_feature_id' "
                             "label from file.");
  int loaded_type;
  node >> loaded_type;
  extr = create(FEATURE_IDS(loaded_type));
  if (extr)
    extr->load_model(fs);
  return extr;
}

cv::Ptr<FeaturesExtractor> FeaturesExtractor::load(const std::string &fname) {
  cv::FileStorage fs(fname, cv::FileStorage::READ);
  if (fs.isOpened())
    return load(fs);
  else
    return nullptr;
}