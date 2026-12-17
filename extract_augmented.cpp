#include "common_code.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <numeric>
#include <random>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {

    if (argc != 5) {
        std::cerr << "Usage: extract_augmented "
                  << "dataset set samples output\n";
        return 1;
    }

    Dataset dataset;

    if (!dataset.load(argv[1], argv[2]))
        return 1;

    int rows = std::stoi(argv[3]);
    int cols = 12964;

    CV_Assert(rows > 0);
    CV_Assert(rows <= static_cast<int>(dataset.size()));

    auto extractor = FeaturesExtractor::create(
        FeaturesExtractor::FSIV_COMBINED
    );

    extractor->set_params({
        0.5, 4, 128, 8, 0, 0.5
    });

    std::vector<size_t> indices(dataset.size());

    std::iota(indices.begin(), indices.end(), 0);

    std::mt19937 rng(1);

    std::shuffle(indices.begin(), indices.end(), rng);

    std::uniform_int_distribution<int> rotation(0, 2);

    cv::Mat X(rows, cols, CV_32F);
    cv::Mat y(rows, 1, CV_32S);

    for (int i = 0; i < rows; i++) {

        size_t idx = indices[i];

        cv::Mat img = dataset.get_sample(idx);

        int r = rotation(rng);

        if (r == 0)
            cv::rotate(img, img, cv::ROTATE_90_CLOCKWISE);

        else if (r == 1)
            cv::rotate(img, img, cv::ROTATE_180);

        else
            cv::rotate(img, img,
                       cv::ROTATE_90_COUNTERCLOCKWISE);

        cv::Mat features = extractor->extract_features(img);

        CV_Assert(features.cols == cols);
        CV_Assert(features.type() == CV_32F);

        features.copyTo(X.row(i));

        y.at<int>(i, 0) = dataset.get_label(idx);

        if ((i + 1) % 500 == 0 || i + 1 == rows)
            std::cout << "Samples: "
                      << i + 1 << "/" << rows
                      << std::endl;
    }

    std::ofstream out(argv[4], std::ios::binary);

    if (!out)
        return 1;

    out.write(reinterpret_cast<char*>(&rows), sizeof(int));
    out.write(reinterpret_cast<char*>(&cols), sizeof(int));

    out.write(reinterpret_cast<char*>(X.data),
              X.total() * X.elemSize());

    out.write(reinterpret_cast<char*>(y.data),
              y.total() * y.elemSize());

    if (!out.good())
        return 1;

    std::cout << "Saved: " << argv[4] << std::endl;

    return 0;
}
