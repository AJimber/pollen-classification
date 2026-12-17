#include "sift_bovw_features.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <numeric>
#include <random>
#include <cmath>

static std::string name_{
    "Dense RootSIFT + Spatial BoVW"
};

static std::string help_{
    "Parameters: vocabulary (512), step (8), "
    "training images (1500), spatial pyramid (1)."
};

SIFTBoVWFeatures::SIFTBoVWFeatures() {
    type_ = FSIV_SIFT_BOVW;
}

const std::string &
SIFTBoVWFeatures::get_extractor_name() const {
    return name_;
}

const std::string &
SIFTBoVWFeatures::get_extractor_help() const {
    return help_;
}

cv::Mat SIFTBoVWFeatures::dense_sift(
    const cv::Mat &img,
    std::vector<cv::KeyPoint> &points
) const {

    int step = 8;

    if (params_.size() > 1)
        step = static_cast<int>(params_[1]);

    CV_Assert(step > 0);

    cv::Mat gray;

    cv::resize(img, gray, cv::Size(128, 128));

    if (gray.channels() == 3)
        cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);

    CV_Assert(gray.type() == CV_8UC1);

    points.clear();

    for (float scale : {8.f, 16.f, 24.f}) {
        for (int y = 8; y < 120; y += step) {
            for (int x = 8; x < 120; x += step) {

                points.emplace_back(
                    static_cast<float>(x),
                    static_cast<float>(y),
                    scale,
                    0.f
                );
            }
        }
    }

    auto sift = cv::SIFT::create();

    cv::Mat descriptors;

    sift->compute(gray, points, descriptors);

    for (int i = 0; i < descriptors.rows; i++) {

        cv::Mat row = descriptors.row(i);

        float sum = static_cast<float>(
            cv::sum(row)[0]
        );

        if (sum > 0) {
            row /= sum;
            cv::sqrt(row, row);
        }
    }

    return descriptors;
}

void SIFTBoVWFeatures::train(const Dataset &dt) {

    int words = 512;
    int samples = 1500;

    if (!params_.empty())
        words = static_cast<int>(params_[0]);

    if (params_.size() > 2)
        samples = static_cast<int>(params_[2]);

    samples = std::min(
        samples, static_cast<int>(dt.size())
    );

    CV_Assert(words > 0 && samples > 0);

    std::mt19937 rng(1);

    std::vector<size_t> indices(dt.size());

    std::iota(indices.begin(), indices.end(), 0);

    std::shuffle(
        indices.begin(), indices.end(), rng
    );

    cv::Mat training;

    for (int i = 0; i < samples; i++) {

        std::vector<cv::KeyPoint> points;

        cv::Mat desc = dense_sift(
            dt.get_sample(indices[i]), points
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
            std::cout << "Vocabulary images: "
                      << i + 1 << "/" << samples
                      << std::endl;
    }

    CV_Assert(training.rows >= words);

    std::cout << "K-means: "
              << training.rows
              << " descriptors, "
              << words << " words."
              << std::endl;

    cv::Mat labels;

    cv::theRNG().state = 1;

    cv::kmeans(
        training,
        words,
        labels,
        cv::TermCriteria(
            cv::TermCriteria::MAX_ITER |
            cv::TermCriteria::EPS,
            50, 0.001
        ),
        1,
        cv::KMEANS_PP_CENTERS,
        vocabulary_
    );

    std::cout << "Vocabulary trained."
              << std::endl;
}

cv::Mat SIFTBoVWFeatures::extract_features(
    const cv::Mat &img
) {

    CV_Assert(!vocabulary_.empty());

    bool spatial = true;

    if (params_.size() > 3)
        spatial = params_[3] != 0;

    int words = vocabulary_.rows;

    int regions = spatial ? 5 : 1;

    cv::Mat features = cv::Mat::zeros(
        1, words * regions, CV_32F
    );

    std::vector<cv::KeyPoint> points;

    cv::Mat desc = dense_sift(img, points);

    if (desc.empty())
        return features;

    cv::BFMatcher matcher(cv::NORM_L2);

    std::vector<cv::DMatch> matches;

    matcher.match(desc, vocabulary_, matches);

    for (const auto &m : matches) {

        int word = m.trainIdx;

        features.at<float>(0, word) += 1.f;

        if (spatial) {

            const auto &p = points[m.queryIdx].pt;

            int x = p.x >= 64 ? 1 : 0;
            int y = p.y >= 64 ? 1 : 0;

            int region = 1 + y * 2 + x;

            features.at<float>(
                0, region * words + word
            ) += 1.f;
        }
    }

    for (int r = 0; r < regions; r++) {

        cv::Mat hist = features.colRange(
            r * words, (r + 1) * words
        );

        cv::normalize(hist, hist, 1, 0, cv::NORM_L1);

        cv::sqrt(hist, hist);

        if (spatial && r > 0)
            hist *= 0.5f;
    }

    cv::normalize(
        features, features, 1, 0, cv::NORM_L2
    );

    return features;
}

bool SIFTBoVWFeatures::save_model(
    cv::FileStorage &fs
) const {

    if (!FeaturesExtractor::save_model(fs))
        return false;

    fs << "fsiv_sift_vocabulary" << vocabulary_;

    return true;
}

bool SIFTBoVWFeatures::load_model(
    cv::FileStorage &fs
) {

    if (!FeaturesExtractor::load_model(fs))
        return false;

    fs["fsiv_sift_vocabulary"] >> vocabulary_;

    return !vocabulary_.empty() &&
           vocabulary_.cols == 128 &&
           vocabulary_.type() == CV_32F;
}
