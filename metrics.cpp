#include "metrics.hpp"

cv::Mat
fsiv_compute_confusion_matrix(const cv::Mat &true_labels,
                              const cv::Mat &predicted_labels,
                              int n_categories)
{
    CV_Assert(true_labels.rows == predicted_labels.rows);
    CV_Assert(true_labels.type() == CV_32SC1);
    CV_Assert(predicted_labels.type() == CV_32SC1);
    cv::Mat cmat = cv::Mat::zeros(n_categories, n_categories, CV_32F);

    for(int i = 0; i < true_labels.rows; i++)
    {
        const int true_l = true_labels.at<std::int32_t>(i);
        CV_Assert((0 <= true_l) && (true_l < n_categories));
        const int predicted_l = predicted_labels.at<std::int32_t>(i);
        CV_Assert((0 <= predicted_l) && (predicted_l < n_categories)); 
        cmat.at<float>(true_l, predicted_l)++;
    }

    CV_Assert(cmat.type() == CV_32FC1);
    CV_Assert(std::abs(cv::sum(cmat)[0] - static_cast<double>(true_labels.rows)) <= 1.0e-6);
    return cmat;
}

cv::Mat
fsiv_compute_recognition_rates(const cv::Mat &cmat)
{
    CV_Assert(!cmat.empty() && cmat.type() == CV_32FC1);
    CV_Assert(cmat.rows == cmat.cols);
    cv::Mat RR = cv::Mat::zeros(cmat.rows, 1, CV_32FC1);

    for(int category = 0; category < cmat.rows; ++category)
    {
        RR.at<float>(category) = 0.0;
        const float total = cv::sum(cmat.row(category))[0];
        if(total > 0.0f)
        {
            RR.at<float>(category) = cmat.at<float>(category, category) / total;
        }
    }

    CV_Assert(RR.rows == cmat.rows && RR.cols == 1);
    CV_Assert(RR.type() == CV_32FC1);
    return RR;
}

float fsiv_compute_accuracy(const cv::Mat &cmat)
{
    CV_Assert(!cmat.empty() && cmat.type() == CV_32FC1);
    CV_Assert(cmat.rows == cmat.cols && cmat.rows > 1);

    float acc = 0.0;

    float total = static_cast<float>(cv::sum(cmat)[0]);
    if(total > 0.0f)
    {
        for(int c = 0; c < cmat.rows; c++)
        {
            acc += cmat.at<float>(c, c);
        }

        acc /= total;
    }

    CV_Assert(acc >= 0.0f && acc <= 1.0f);
    return acc;
}

float fsiv_compute_mean_recognition_rate(const cv::Mat &RRs)
{
    float m_rr = 0.0;

    m_rr = cv::mean(RRs)[0];

    return m_rr;
}
