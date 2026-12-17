#include "fisher_features.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>

static std::string name_{
    "Dense RootSIFT + Fisher Vectors"
};

static std::string help_{
    "Parameters: Gaussians (128), "
    "PCA dimensions (64), step (8), "
    "training images (1500)."
};

FisherFeatures::FisherFeatures() {
    type_ = FSIV_FISHER;
}

const std::string &
FisherFeatures::get_extractor_name() const {
    return name_;
}

const std::string &
FisherFeatures::get_extractor_help() const {
    return help_;
}

cv::Mat FisherFeatures::dense_sift(
    const cv::Mat &img
) const {

    int step = params_.size() > 2
        ? static_cast<int>(params_[2]) : 8;

    CV_Assert(step > 0);

    cv::Mat gray;

    cv::resize(img, gray, cv::Size(128, 128));

    if (gray.channels() == 3)
        cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);

    CV_Assert(gray.type() == CV_8UC1);

    std::vector<cv::KeyPoint> points;

    for (float scale : {8.f, 16.f, 24.f}) {
        for (int y = 8; y < 120; y += step) {
            for (int x = 8; x < 120; x += step) {
                points.emplace_back(
                    float(x), float(y), scale, 0.f
                );
            }
        }
    }

    auto sift = cv::SIFT::create();

    cv::Mat descriptors;

    sift->compute(gray, points, descriptors);

    for (int i = 0; i < descriptors.rows; i++) {

        cv::Mat row = descriptors.row(i);

        double sum = cv::sum(row)[0];

        if (sum > 0) {
            row /= sum;
            cv::sqrt(row, row);
        }
    }

    return descriptors;
}

void FisherFeatures::train(const Dataset &dt) {

    int K = params_.size() > 0
        ? static_cast<int>(params_[0]) : 128;

    int D = params_.size() > 1
        ? static_cast<int>(params_[1]) : 64;

    int samples = params_.size() > 3
        ? static_cast<int>(params_[3]) : 1500;

    samples = std::min(samples, int(dt.size()));

    CV_Assert(K > 0 && D > 0 && D <= 128);
    CV_Assert(samples > 0);

    std::mt19937 rng(1);

    std::vector<size_t> indices(dt.size());

    std::iota(indices.begin(), indices.end(), 0);

    std::shuffle(
        indices.begin(), indices.end(), rng
    );

    cv::Mat training;

    for (int i = 0; i < samples; i++) {

        cv::Mat desc = dense_sift(
            dt.get_sample(indices[i])
        );

        std::vector<int> rows(desc.rows);

        std::iota(rows.begin(), rows.end(), 0);

        std::shuffle(
            rows.begin(), rows.end(), rng
        );

        int count = std::min(64, desc.rows);

        for (int j = 0; j < count; j++)
            training.push_back(desc.row(rows[j]));

        if ((i + 1) % 250 == 0 || i + 1 == samples)
            std::cout << "Training images: "
                      << i + 1 << "/" << samples
                      << std::endl;
    }

    CV_Assert(training.rows >= K);
    CV_Assert(training.rows > D);

    std::cout << "Computing local PCA..."
              << std::endl;

    pca_ = cv::PCA(
        training,
        cv::Mat(),
        cv::PCA::DATA_AS_ROW,
        D
    );

    cv::Mat projected = pca_.project(training);

    std::cout << "Training GMM: "
              << projected.rows
              << " descriptors, "
              << K << " Gaussians."
              << std::endl;

    auto em = cv::ml::EM::create();

    em->setClustersNumber(K);

    em->setCovarianceMatrixType(
        cv::ml::EM::COV_MAT_DIAGONAL
    );

    em->setTermCriteria(
        cv::TermCriteria(
            cv::TermCriteria::MAX_ITER |
            cv::TermCriteria::EPS,
            50, 0.001
        )
    );

    cv::theRNG().state = 1;

    CV_Assert(em->trainEM(projected));

    em->getMeans().convertTo(means_, CV_32F);

    em->getWeights().convertTo(weights_, CV_32F);

    std::vector<cv::Mat> covs;

    em->getCovs(covs);

    variances_.create(K, D, CV_32F);

    for (int k = 0; k < K; k++) {

        cv::Mat covariance;

        covs[k].convertTo(covariance, CV_32F);

        for (int d = 0; d < D; d++) {

            variances_.at<float>(k, d) =
                std::max(
                    covariance.at<float>(d, d),
                    1e-6f
                );
        }
    }

    CV_Assert(cv::checkRange(means_));
    CV_Assert(cv::checkRange(variances_));
    CV_Assert(cv::checkRange(weights_));

    std::cout << "GMM trained."
              << std::endl;
}

cv::Mat FisherFeatures::extract_features(
    const cv::Mat &img
) {

    CV_Assert(!means_.empty());

    int K = means_.rows;
    int D = means_.cols;

    cv::Mat fv = cv::Mat::zeros(
        1, 2 * K * D, CV_32F
    );

    cv::Mat desc = dense_sift(img);

    if (desc.empty())
        return fv;

    cv::Mat X = pca_.project(desc);

    int N = X.rows;

    cv::Mat inverseVariance;

    cv::divide(1.0, variances_, inverseVariance);

    cv::Mat sigma;

    cv::sqrt(variances_, sigma);

    cv::Mat meanScaled =
        means_.mul(inverseVariance);

    cv::Mat squared = X.mul(X);

    // Vectorized Gaussian log probabilities.
    cv::Mat scores =
        squared * inverseVariance.t();

    scores *= -0.5f;

    scores += X * meanScaled.t();

    for (int k = 0; k < K; k++) {

        double constant = std::log(
            std::max(weights_.at<float>(0, k), 1e-12f)
        );

        for (int d = 0; d < D; d++) {

            float mu = means_.at<float>(k, d);
            float var = variances_.at<float>(k, d);

            constant -= 0.5 * (
                std::log(var) + mu * mu / var
            );
        }

        scores.col(k) += constant;
    }

    // Stable posterior probabilities.
    for (int i = 0; i < N; i++) {

        cv::Mat row = scores.row(i);

        double maximum;

        cv::minMaxLoc(row, nullptr, &maximum);

        row -= maximum;

        cv::exp(row, row);

        double total = cv::sum(row)[0];

        CV_Assert(total > 0);

        row /= total;
    }

    cv::Mat first = scores.t() * X;

    cv::Mat second = scores.t() * squared;

    cv::Mat counts;

    cv::reduce(
        scores, counts, 0,
        cv::REDUCE_SUM, CV_32F
    );

    // First and second order Fisher statistics.
    for (int k = 0; k < K; k++) {

        float weight = std::max(
            weights_.at<float>(0, k), 1e-12f
        );

        float count = counts.at<float>(0, k);

        float norm1 = N * std::sqrt(weight);

        float norm2 = N * std::sqrt(2.f * weight);

        for (int d = 0; d < D; d++) {

            float mu = means_.at<float>(k, d);

            float var = variances_.at<float>(k, d);

            float stddev = sigma.at<float>(k, d);

            float s1 = first.at<float>(k, d);

            float s2 = second.at<float>(k, d);

            float u = (s1 - mu * count)
                / (stddev * norm1);

            float v = (
                (s2 - 2.f * mu * s1
                 + mu * mu * count) / var
                - count
            ) / norm2;

            fv.at<float>(0, k * D + d) = u;

            fv.at<float>(0, K * D + k * D + d) = v;
        }
    }

    // Signed square root (power normalization).
    for (int i = 0; i < fv.cols; i++) {

        float v = fv.at<float>(0, i);

        fv.at<float>(0, i) =
            std::copysign(
                std::sqrt(std::abs(v)), v
            );
    }

    cv::normalize(fv, fv, 1, 0, cv::NORM_L2);

    CV_Assert(cv::checkRange(fv));

    return fv;
}

bool FisherFeatures::save_model(
    cv::FileStorage &fs
) const {

    if (!FeaturesExtractor::save_model(fs))
        return false;

    fs << "fsiv_fisher_pca_mean" << pca_.mean;
    fs << "fsiv_fisher_pca_vectors" << pca_.eigenvectors;
    fs << "fsiv_fisher_pca_values" << pca_.eigenvalues;

    fs << "fsiv_fisher_means" << means_;
    fs << "fsiv_fisher_variances" << variances_;
    fs << "fsiv_fisher_weights" << weights_;

    return true;
}

bool FisherFeatures::load_model(
    cv::FileStorage &fs
) {

    if (!FeaturesExtractor::load_model(fs))
        return false;

    fs["fsiv_fisher_pca_mean"] >> pca_.mean;
    fs["fsiv_fisher_pca_vectors"] >> pca_.eigenvectors;
    fs["fsiv_fisher_pca_values"] >> pca_.eigenvalues;

    fs["fsiv_fisher_means"] >> means_;
    fs["fsiv_fisher_variances"] >> variances_;
    fs["fsiv_fisher_weights"] >> weights_;

    return !means_.empty() &&
           !variances_.empty() &&
           !weights_.empty() &&
           !pca_.eigenvectors.empty() &&
           means_.size() == variances_.size() &&
           weights_.rows == 1 &&
           weights_.cols == means_.rows &&
           pca_.eigenvectors.rows == means_.cols;
}
