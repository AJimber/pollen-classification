#include "common_code.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {

    if (argc != 6) {
        std::cerr << "Usage: extract_rotated "
                  << "dataset set angle output\n";
        return 1;
    }

    Dataset dataset;

    if (!dataset.load(argv[1], argv[2]))
        return 1;

    int angle = std::stoi(argv[3]);

    CV_Assert(angle == 0 || angle == 90 ||
              angle == 180 || angle == 270);

    auto extractor = FeaturesExtractor::load(
        std::string(argv[5])
    );

    CV_Assert(extractor != nullptr);

    int rows = static_cast<int>(dataset.size());
    int cols = extractor->extract_features(
        dataset.get_sample(0)
    ).cols;

    cv::Mat X(rows, cols, CV_32F);
    cv::Mat y(rows, 1, CV_32S);

    for (int i = 0; i < rows; i++) {

        cv::Mat img = dataset.get_sample(i);

        if (angle == 90)
            cv::rotate(img, img, cv::ROTATE_90_CLOCKWISE);

        else if (angle == 180)
            cv::rotate(img, img, cv::ROTATE_180);

        else if (angle == 270)
            cv::rotate(img, img,
                       cv::ROTATE_90_COUNTERCLOCKWISE);

        cv::Mat features = extractor->extract_features(img);

        CV_Assert(features.cols == cols);

        features.copyTo(X.row(i));

        y.at<int>(i, 0) = dataset.get_label(i);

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
