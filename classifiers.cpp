#include "classifiers.hpp"
#include <opencv2/core/persistence.hpp>

cv::Ptr<cv::ml::StatModel> fsiv_create_knn_classifier(int K) {
  cv::Ptr<cv::ml::KNearest> knn;

  knn = cv::ml::KNearest::create();
  knn->setAlgorithmType(cv::ml::KNearest::BRUTE_FORCE);
  knn->setDefaultK(K);
  knn->setIsClassifier(true);

  CV_Assert(knn != nullptr);
  return knn;
}

cv::Ptr<cv::ml::StatModel>
fsiv_create_svm_classifier(int Kernel, float C, float degree, float gamma) {
  cv::Ptr<cv::ml::SVM> svm;

  svm = cv::ml::SVM::create();
  svm->setType(cv::ml::SVM::C_SVC);
  svm->setKernel(Kernel);
  svm->setC(C);
  svm->setDegree(degree);
  svm->setGamma(gamma);

  CV_Assert(svm != nullptr);
  return svm;
}

cv::Ptr<cv::ml::StatModel> fsiv_create_rtrees_classifier(int V, int T,
                                                         float E) {
  cv::Ptr<cv::ml::RTrees> rtrees;

  rtrees = cv::ml::RTrees::create();
  rtrees->setActiveVarCount(V);
  rtrees->setTermCriteria(cv::TermCriteria(
      cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS,
      T, E));

  CV_Assert(rtrees != nullptr);
  return rtrees;
}

void fsiv_train_classifier(cv::Ptr<cv::ml::StatModel> &clf, cv::Mat const &X,
                           cv::Mat const &y) {
  CV_Assert(clf != nullptr);

  clf->train(X, cv::ml::ROW_SAMPLE, y);

  CV_Assert(clf->isTrained());
}

cv::Mat fsiv_predict_labels(cv::Ptr<cv::ml::StatModel> &clf, cv::Mat const &X) {
  CV_Assert(clf != nullptr);
  CV_Assert(clf->isTrained());
  cv::Mat predictions;

  clf->predict(X, predictions);
  predictions.convertTo(predictions, CV_32S);

  CV_Assert(predictions.rows == X.rows);
  CV_Assert(predictions.type() == CV_32SC1);
  return predictions;
}

void fsiv_save_classifier_model(cv::Ptr<cv::ml::StatModel> &clf,
                                cv::FileStorage &fs) {
  CV_Assert(fs.isOpened());
  fs << clf->getDefaultName() << "{";
  clf->write(fs);
  fs << "}";
  int id = -1;
  if (dynamic_cast<cv::ml::KNearest *>(clf.get()))
    id = 0;
  else if (dynamic_cast<cv::ml::SVM *>(clf.get()))
    id = 1;
  else if (dynamic_cast<cv::ml::RTrees *>(clf.get()))
    id = 2;
  else
    throw std::runtime_error("Error: unknown classifier type.");
  fs << "fsiv_classifier_type" << id;
}

cv::Ptr<cv::ml::StatModel> fsiv_load_knn_classifier_model(cv::FileStorage &fs) {
  CV_Assert(fs.isOpened());
  cv::Ptr<cv::ml::StatModel> clsf = nullptr;
  auto node = fs["opencv_ml_knn"]; // Get the node with the saved model.
  if (!node.empty()) {

    clsf = cv::Algorithm::read<cv::ml::KNearest>(node);

  }
  return clsf;
}

cv::Ptr<cv::ml::StatModel> fsiv_load_svm_classifier_model(cv::FileStorage &fs) {
  CV_Assert(fs.isOpened());
  cv::Ptr<cv::ml::StatModel> clsf = nullptr;
  auto node = fs["opencv_ml_svm"]; // Get the node with the saved model.
  if (!node.empty()) {
    clsf = cv::Algorithm::read<cv::ml::SVM>(node);
  }
  return clsf;
}

cv::Ptr<cv::ml::StatModel>
fsiv_load_rtrees_classifier_model(cv::FileStorage &fs) {
  CV_Assert(fs.isOpened());
  cv::Ptr<cv::ml::StatModel> clsf = nullptr;
  auto node = fs["opencv_ml_rtrees"]; // Get the node with the saved model.
  if (!node.empty()) {
    clsf = cv::Algorithm::read<cv::ml::RTrees>(node);
  }
  return clsf;
}

cv::Ptr<cv::ml::StatModel> fsiv_load_classifier_model(cv::FileStorage &fs) {
  CV_Assert(fs.isOpened());
  int id = -1;
  fs["fsiv_classifier_type"] >> id;
  cv::Ptr<cv::ml::StatModel> clsf;
  switch (id) {
  case 0: {
    clsf = fsiv_load_knn_classifier_model(fs);
    cv::ml::KNearest *clfs_ = dynamic_cast<cv::ml::KNearest *>(clsf.get());
    std::cout << "Loaded a KNN classifier: K=" << clfs_->getDefaultK()
              << std::endl;
    break;
  }
  case 1: {
    clsf = fsiv_load_svm_classifier_model(fs);
    cv::ml::SVM *clfs_ = dynamic_cast<cv::ml::SVM *>(clsf.get());
    std::cout << "Loaded a SVM classifier:" << " K=" << clfs_->getKernelType()
              << " C=" << clfs_->getC() << " D=" << clfs_->getDegree()
              << " G=" << clfs_->getGamma() << std::endl;
    break;
  }
  case 2: {
    clsf = fsiv_load_rtrees_classifier_model(fs);
    cv::ml::RTrees *clfs_ = dynamic_cast<cv::ml::RTrees *>(clsf.get());
    std::cout << "Loaded a RTrees classifier with " << clfs_->getRoots().size()
              << " trees." << std::endl;
    break;
  }
  default: {
    throw std::runtime_error("Unknown classifier id: " + std::to_string(id));
  }
  }
  return clsf;
}
