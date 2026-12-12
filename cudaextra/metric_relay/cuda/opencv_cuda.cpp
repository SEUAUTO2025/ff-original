#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaimgproc.hpp>
#include <opencv2/cudafeatures2d.hpp>
#include <opencv2/cudaoptflow.hpp>
#include "aligned_lk.hpp"

namespace py = pybind11;
using Image = py::array_t<unsigned char, py::array::c_style | py::array::forcecast>;
using Points = py::array_t<float, py::array::c_style | py::array::forcecast>;

class CudaTracker {
    cv::cuda::GpuMat previous, current, points, next, status, error, detected;
    cv::Ptr<cv::cuda::CornersDetector> detector;
    cv::Ptr<cv::cuda::SparsePyrLKOpticalFlow> flow;
    bool use_aligned_lk;
    AlignedSparseLK aligned_lk;
public:
    CudaTracker(int maximum, int device, bool aligned) : use_aligned_lk(aligned) {
        cv::cuda::setDevice(device);
        detector = cv::cuda::createGoodFeaturesToTrackDetector(CV_8UC1, maximum, .01, 7., 5, false);
        if (!use_aligned_lk)
            flow = cv::cuda::SparsePyrLKOpticalFlow::create(cv::Size(21,21), 3, 18, false);
    }
    void set_frame(Image image) {
        if (image.ndim()!=2) throw std::invalid_argument("Expected grayscale H x W image");
        std::swap(previous, current);
        cv::Mat host(image.shape(0), image.shape(1), CV_8UC1, image.mutable_data());
        current.upload(host);
        if (use_aligned_lk)
            aligned_lk.advance(current);
    }
    Points corners() {
        detector->detect(current, detected);
        const int n = detected.empty() ? 0 : detected.cols;
        Points output({n, 2});
        if (n) {
            cv::Mat host(1, n, CV_32FC2, output.mutable_data());
            detected.download(host);
        }
        return output;
    }
    py::tuple track(Points xy) {
        if (xy.ndim()!=2 || xy.shape(1)!=2) throw std::invalid_argument("Expected N x 2 points");
        const int n=xy.shape(0);
        Points uv({n,2});
        py::array_t<unsigned char> good(n);
        py::array_t<float> err(n);
        if (n) {
            if (previous.size()!=current.size()) throw std::invalid_argument("Tracking image sizes differ");
            cv::Mat host(1,n,CV_32FC2,xy.mutable_data());
            points.upload(host);
            if (use_aligned_lk)
                aligned_lk.calc(points, next, status, error);
            else
                flow->calc(previous,current,points,next,status,error);
            cv::Mat q(1,n,CV_32FC2,uv.mutable_data()); next.download(q);
            cv::Mat s(1,n,CV_8UC1,good.mutable_data()); status.download(s);
            cv::Mat e(1,n,CV_32FC1,err.mutable_data()); error.download(e);
        }
        return py::make_tuple(uv,good,err);
    }
};

PYBIND11_MODULE(_opencv_cuda, m) {
    py::class_<CudaTracker>(m,"CudaTracker")
        .def(py::init<int,int,bool>(), py::arg("maximum"), py::arg("device"), py::arg("aligned") = false)
        .def("set_frame",&CudaTracker::set_frame)
        .def("corners",&CudaTracker::corners)
        .def("track",&CudaTracker::track);
}
