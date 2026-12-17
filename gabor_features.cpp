#include "gabor_features.hpp"

#include <opencv2/imgproc.hpp>

static std::string name_{"Gabor"};

static std::string help_{
    "Gabor texture descriptor. Parameters: "
    "grid (4), orientations (8), scales (3)."
};

GaborFeatures::GaborFeatures() {
    type_ = FSIV_GABOR;
}

const std::string &GaborFeatures::get_extractor_name() const {
    return name_;
}

const std::string &GaborFeatures::get_extractor_help() const {
    return help_;
}

cv::Mat GaborFeatures::extract_features(const cv::Mat &img) {

    CV_Assert(img.type() == CV_8UC1);

    int grid = 4;
    int orientations = 8;
    int scales = 3;

    if (!params_.empty())
        grid = static_cast<int>(params_[0]);

    if (params_.size() > 1)
        orientations = static_cast<int>(params_[1]);

    if (params_.size() > 2)
        scales = static_cast<int>(params_[2]);

    CV_Assert(grid > 0 && grid <= img.rows && grid <= img.cols);
    CV_Assert(orientations > 0);
    CV_Assert(scales > 0 && scales <= 3);

    cv::Mat image;

    img.convertTo(image, CV_32F, 1.0 / 255.0);

    const double wavelengths[] = {4.0, 8.0, 16.0};

    cv::Mat features(
        1, scales * orientations * grid * grid * 2,
        CV_32F
    );

    int index = 0;

    for (int s = 0; s < scales; s++) {

        double lambda = wavelengths[s];
        double sigma = 0.56 * lambda;

        int ksize = 2 * cvCeil(3 * sigma) + 1;

        for (int o = 0; o < orientations; o++) {

            double theta = o * CV_PI / orientations;

            cv::Mat kernel = cv::getGaborKernel(
                cv::Size(ksize, ksize),
                sigma,
                theta,
                lambda,
                0.5,
                0,
                CV_32F
            );

            kernel -= cv::mean(kernel)[0];

            cv::normalize(
                kernel, kernel, 1.0, 0.0, cv::NORM_L2
            );

            cv::Mat response;

            cv::filter2D(image, response, CV_32F, kernel);

            response = cv::abs(response);

            for (int r = 0; r < grid; r++) {
                for (int c = 0; c < grid; c++) {

                    int x0 = c * image.cols / grid;
                    int x1 = (c + 1) * image.cols / grid;

                    int y0 = r * image.rows / grid;
                    int y1 = (r + 1) * image.rows / grid;

                    cv::Rect region(
                        x0, y0, x1 - x0, y1 - y0
                    );

                    cv::Scalar mean, stddev;

                    cv::meanStdDev(
                        response(region), mean, stddev
                    );

                    features.at<float>(0, index++) = mean[0];

                    features.at<float>(0, index++) = stddev[0];
                }
            }
        }
    }

    cv::normalize(
        features, features, 1.0, 0.0, cv::NORM_L2
    );

    return features;
}