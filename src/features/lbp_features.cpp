#include "lbp_features.hpp"
#include <opencv2/imgproc.hpp>
#include <array>

static std::string name_{"LBP"};
static std::string help_{
    "Spatial LBP. Parameters: grid (1), "
    "rotation invariant (0)."
};

LBPFeatures::LBPFeatures() {
    type_ = FSIV_LBP;
}

const std::string &LBPFeatures::get_extractor_name() const {
    return name_;
}

const std::string &LBPFeatures::get_extractor_help() const {
    return help_;
}

cv::Mat LBPFeatures::extract_features(const cv::Mat &img) {

    CV_Assert(img.type() == CV_8UC1);

    int grid = 1;
    bool rotation = false;

    if (!params_.empty())
        grid = static_cast<int>(params_[0]);

    if (params_.size() > 1)
        rotation = params_[1] != 0;

    CV_Assert(grid > 0 && grid <= img.rows && grid <= img.cols);

    static const auto lut = [] {

        std::array<int, 256> table{};
        std::array<int, 256> mapping{};

        mapping.fill(-1);

        int next = 0;

        for (int i = 0; i < 256; i++) {

            int code = i;
            int minimum = i;

            for (int r = 0; r < 8; r++) {

                code = ((code >> 1) | (code << 7)) & 255;

                if (code < minimum)
                    minimum = code;
            }

            if (mapping[minimum] == -1)
                mapping[minimum] = next++;

            table[i] = mapping[minimum];
        }

        return table;
    }();

    int bins = rotation ? 36 : 256;

    cv::Mat hist = cv::Mat::zeros(
        grid * grid, bins, CV_32F
    );

    const int dx[] = {-1,-1,0,1,1,1,0,-1};
    const int dy[] = {0,1,1,1,0,-1,-1,-1};

    for (int i = 1; i < img.rows - 1; i++) {
        for (int j = 1; j < img.cols - 1; j++) {

            uchar center = img.at<uchar>(i, j);

            int code = 0;

            if (rotation) {

                for (int k = 0; k < 8; k++) {

                    if (img.at<uchar>(
                        i + dx[k], j + dy[k]
                    ) >= center)

                        code |= (1 << k);
                }

                code = lut[code];

            } else {

                int bit = 0;

                for (int x = -1; x <= 1; x++) {
                    for (int y = -1; y <= 1; y++) {

                        if (x == 0 && y == 0)
                            continue;

                        if (img.at<uchar>(
                            i+x, j+y
                        ) >= center)

                            code |= (1 << bit);

                        bit++;
                    }
                }
            }

            int row = i * grid / img.rows;
            int col = j * grid / img.cols;
            int region = row * grid + col;

            hist.at<float>(region, code)++;
        }
    }

    for (int i = 0; i < hist.rows; i++) {

        cv::Mat region = hist.row(i);

        cv::normalize(
            region, region, 1.0, 0.0, cv::NORM_L1
        );
    }

    return hist.reshape(1, 1);
}