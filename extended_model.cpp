#include "extended_model.hpp"
#include "features.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/ml.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <unistd.h>
#include <cstdlib>

namespace {
namespace fs = std::filesystem;
const std::array<const char*, 6> names = {{
    "svm.yml", "combined.yml", "fisher.yml", "fisher_pca.yml",
    "normalized_fisher_pca.yml", "config.yml"
}};
struct TempDir {
    fs::path path;
    TempDir() {
        std::string s = (fs::temp_directory_path()/"pollen-XXXXXX").string();
        std::vector<char> b(s.begin(),s.end()); b.push_back(0);
        char* p = ::mkdtemp(b.data());
        if (!p) throw std::runtime_error("Cannot create model temporary directory");
        path = p;
    }
    ~TempDir() { std::error_code e; fs::remove_all(path,e); }
};
void unpack(const std::string& model, const fs::path& out) {
    std::ifstream in(model,std::ios::binary);
    char magic[8];
    if (!in.read(magic,8) || std::string(magic,8)!="POLLEN01")
        throw std::runtime_error("Invalid POLLEN01 model header");
    std::vector<char> buffer(1024*1024);
    for (auto name : names) {
        std::uint64_t size=0;
        for (int j=0;j<8;++j) {
            int c=in.get(); if(c==EOF) throw std::runtime_error("Truncated model");
            size |= std::uint64_t(c) << (8*j);
        }
        if (size==0 || size>fs::file_size(model)) throw std::runtime_error("Invalid section size");
        std::ofstream f(out/name,std::ios::binary);
        if(!f) throw std::runtime_error("Cannot write model section");
        while(size) {
            auto n=static_cast<std::streamsize>(std::min<std::uint64_t>(size,buffer.size()));
            if(!in.read(buffer.data(),n) || !f.write(buffer.data(),n))
                throw std::runtime_error("Truncated model or insufficient disk space");
            size-=static_cast<std::uint64_t>(n);
        }
        f.close(); if(!f) throw std::runtime_error("Cannot close model section");
    }
    if(in.peek()!=EOF) throw std::runtime_error("Unexpected model trailing data");
}
cv::Mat l2(const cv::Mat& x) {
    CV_Assert(x.type()==CV_32F && x.rows==1);
    return x / std::max(cv::norm(x,cv::NORM_L2),1e-12);
}
cv::Mat cat(std::initializer_list<cv::Mat> xs) {
    cv::Mat out; cv::hconcat(std::vector<cv::Mat>(xs),out); return out;
}
cv::Mat central_mask(const cv::Mat& img, bool normalize_mode, bool& usable) {
    cv::Mat mask,labels,stats,centers;
    cv::compare(img,5,mask,cv::CMP_GT); mask/=255;
    cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_ELLIPSE,{3,3}));
    int n=cv::connectedComponentsWithStats(mask,labels,stats,centers);
    int cx=img.cols/2,cy=img.rows/2;
    int chosen=labels.at<int>(cy,cx);
    auto valid=[&](int i){return i>0 && i<n && stats.at<int>(i,cv::CC_STAT_AREA)>=40;};
    if(!valid(chosen)) {
        chosen=0; int best=std::numeric_limits<int>::max();
        for(int i=1;i<n;++i) if(valid(i)) {
            int nearest=std::numeric_limits<int>::max();
            for(int y=0;y<img.rows;++y) for(int x=0;x<img.cols;++x)
                if(labels.at<int>(y,x)==i) nearest=std::min(nearest,(x-cx)*(x-cx)+(y-cy)*(y-cy));
            if(nearest<best) {best=nearest;chosen=i;}
        }
    }
    usable=false;
    cv::Mat obj=cv::Mat::zeros(img.size(),CV_8U);
    if(!chosen) return obj;
    cv::compare(labels,chosen,obj,cv::CMP_EQ); obj/=255;
    cv::Mat dist; cv::distanceTransform(obj,dist,cv::DIST_L2,5);
    int sx=0,sy=0; double best=-1;
    for(int y=0;y<img.rows;++y) for(int x=0;x<img.cols;++x) {
        double score=dist.at<float>(y,x)*std::exp(-((x-cx)*(x-cx)+(y-cy)*(y-cy))/(2.0*24*24));
        if(score>best) {best=score;sx=x;sy=y;}
    }
    double r=dist.at<float>(sy,sx);
    if(r<3) {usable=!normalize_mode;return obj;}
    double limit=(1.35*r)*(1.35*r);
    for(int y=0;y<img.rows;++y) for(int x=0;x<img.cols;++x)
        if((x-sx)*(x-sx)+(y-sy)*(y-sy)>limit) obj.at<unsigned char>(y,x)=0;
    usable=true; return obj;
}
cv::Mat normalize_image(const cv::Mat& img) {
    bool ok; cv::Mat obj=central_mask(img,true,ok);
    if(!ok || !cv::countNonZero(obj)) return img.clone();
    cv::Rect b=cv::boundingRect(obj);
    cv::Mat clean=cv::Mat::zeros(img.size(),img.type()); img.copyTo(clean,obj);
    double scale=108.0/std::max(b.width,b.height);
    cv::Mat resized; cv::resize(clean(b),resized,
        {std::max(1,int(std::nearbyint(b.width*scale))),std::max(1,int(std::nearbyint(b.height*scale)))},0,0,cv::INTER_CUBIC);
    cv::Mat out=cv::Mat::zeros(128,128,CV_8U);
    resized.copyTo(out(cv::Rect((128-resized.cols)/2,(128-resized.rows)/2,resized.cols,resized.rows)));
    return out;
}
cv::Mat morphology(const cv::Mat& input) {
    cv::Mat img; cv::resize(input,img,{128,128});
    bool usable; cv::Mat obj=central_mask(img,false,usable);
    cv::Mat out=cv::Mat::zeros(1,95,CV_32F); float* f=out.ptr<float>();
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(obj.clone(),contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_NONE);
    if(contours.empty()) return out;
    auto it=std::max_element(contours.begin(),contours.end(),[](const auto& a,const auto& b){return cv::contourArea(a)<cv::contourArea(b);});
    const auto& c=*it;
    double area=cv::contourArea(c), per=cv::arcLength(c,true);
    if(area<=0 || per<=0) return out;
    auto b=cv::boundingRect(c); std::vector<cv::Point> hull; cv::convexHull(c,hull);
    cv::Point2f ctr; float r; cv::minEnclosingCircle(c,ctr,r);
    double ecc=0;
    if(c.size()>=5) {
        auto e=cv::fitEllipse(c); double a=std::max(e.size.width,e.size.height), bb=std::min(e.size.width,e.size.height);
        ecc=std::sqrt(std::max(0.0,1.0-std::pow(bb/std::max(a,1e-8),2)));
    }
    cv::Mat gray; img.convertTo(gray,CV_32F,1.0/255); cv::Scalar mu,sd; cv::meanStdDev(gray,mu,sd,obj);
    double geom[]={area/16384,per/512,b.width/128.,b.height/128.,double(std::min(b.width,b.height))/std::max(b.width,b.height),4*CV_PI*area/(per*per+1e-8),area/(cv::contourArea(hull)+1e-8),area/(b.width*b.height+1e-8),r/64.,ecc,mu[0],sd[0]};
    for(int i=0;i<12;++i) f[i]=float(geom[i]);
    cv::Moments m=cv::moments(c); double hu[7]; cv::HuMoments(m,hu);
    for(int i=0;i<7;++i) f[12+i]=float(-(hu[i]>0?1:hu[i]<0?-1:0)*std::log10(std::abs(hu[i])+1e-12));
    std::vector<double> arc(c.size()+1,0);
    for(size_t i=0;i<c.size();++i) arc[i+1]=arc[i]+cv::norm(c[(i+1)%c.size()]-c[i]);
    cv::Mat z(1,128,CV_64FC2); cv::Vec2d avg(0,0); size_t j=0;
    for(int i=0;i<128;++i) {
        double p=arc.back()*i/128.; while(j+1<c.size() && arc[j+1]<=p) ++j;
        double t=(p-arc[j])/std::max(arc[j+1]-arc[j],1e-12);
        auto a=c[j],bb=c[(j+1)%c.size()]; cv::Vec2d v(a.x+t*(bb.x-a.x),a.y+t*(bb.y-a.y));
        z.at<cv::Vec2d>(0,i)=v; avg+=v;
    }
    avg*=1./128;
    for(int i=0;i<128;++i) z.at<cv::Vec2d>(0,i)-=avg;
    cv::Mat spec; cv::dft(z,spec);
    double fn=0; double fourier[16];
    for(int i=1;i<=16;++i) {double v=cv::norm(spec.at<cv::Vec2d>(0,i))+cv::norm(spec.at<cv::Vec2d>(0,128-i));fourier[i-1]=v;fn+=v*v;}
    for(int i=0;i<16;++i) f[19+i]=float(fourier[i]/(std::sqrt(fn)+1e-8));
    double cx=m.m10/m.m00,cy=m.m01/m.m00,radmax=1;
    cv::Mat radial(img.size(),CV_64F);
    for(int y=0;y<img.rows;++y) for(int x=0;x<img.cols;++x) {
        double v=std::hypot(x-cx,y-cy);radial.at<double>(y,x)=v;
        if(obj.at<unsigned char>(y,x)) radmax=std::max(radmax,v);
    }
    radial/=radmax;
    cv::Mat gx,gy,grad,lap;cv::Sobel(gray,gx,CV_32F,1,0);cv::Sobel(gray,gy,CV_32F,0,1);cv::magnitude(gx,gy,grad);cv::Laplacian(gray,lap,CV_32F);lap=cv::abs(lap);
    for(int i=0;i<12;++i) {
        cv::Mat lo,hi,region;cv::compare(radial,i/12.,lo,cv::CMP_GE);cv::compare(radial,(i+1)/12.,hi,cv::CMP_LE);region=lo&hi&obj;
        if(cv::countNonZero(region)) {
            cv::Scalar gm,gs,dm,ds;cv::meanStdDev(gray,gm,gs,region);cv::meanStdDev(grad,dm,ds,region);
            int p=35+5*i;f[p]=float(gm[0]);f[p+1]=float(gs[0]);f[p+2]=float(dm[0]);f[p+3]=float(ds[0]);f[p+4]=float(cv::mean(lap,region)[0]);
        }
    }
    CV_Assert(cv::checkRange(out));return out;
}
cv::PCA read_pca(const fs::path& path) {
    cv::FileStorage f(path.string(),cv::FileStorage::READ);CV_Assert(f.isOpened());cv::PCA p;
    f["mean"]>>p.mean;f["eigenvectors"]>>p.eigenvectors;f["eigenvalues"]>>p.eigenvalues;
    CV_Assert(!p.mean.empty() && p.eigenvectors.rows==2048);return p;
}
cv::Mat rotate_image(const cv::Mat& x,int a) {
    if(a==0)return x;cv::Mat y;cv::rotate(x,y,a==1?cv::ROTATE_90_CLOCKWISE:a==2?cv::ROTATE_180:cv::ROTATE_90_COUNTERCLOCKWISE);return y;
}
struct Model {
    cv::Ptr<cv::ml::SVM> svm;
    cv::Ptr<FeaturesExtractor> h,f;
    cv::PCA fp,nfp;
    cv::Mat mean,std,sv,svnorm;
    std::vector<float> weights,fusion_weights;
    std::vector<cv::Mat> alphas,indices;std::vector<double> rho;
    explicit Model(const fs::path& dir) {
        h=FeaturesExtractor::load((dir/"combined.yml").string()); f=FeaturesExtractor::load((dir/"fisher.yml").string());
        CV_Assert(h && f);
        fp=read_pca(dir/"fisher_pca.yml");nfp=read_pca(dir/"normalized_fisher_pca.yml");
        cv::FileStorage c((dir/"config.yml").string(),cv::FileStorage::READ);CV_Assert(c.isOpened());
        c["mean"]>>mean;c["std"]>>std;c["tta_weights"]>>weights;c["fusion_weights"]>>fusion_weights;
        CV_Assert(mean.total()==95 && std.total()==95 && weights.size()==4 && fusion_weights.size()==3);
        svm=cv::ml::SVM::load((dir/"svm.yml").string()); CV_Assert(svm && svm->isTrained() && svm->getVarCount()==8287 && svm->getKernelType()==cv::ml::SVM::RBF);
        sv=svm->getSupportVectors();svnorm.create(1,sv.rows,CV_32F);
        for(int i=0;i<sv.rows;++i)svnorm.at<float>(0,i)=float(sv.row(i).dot(sv.row(i)));
        for(int i=0;i<105;++i){cv::Mat a,j;rho.push_back(svm->getDecisionFunction(i,a,j));alphas.push_back(a.reshape(1,1));indices.push_back(j.reshape(1,1));}
    }
    cv::Mat features(const cv::Mat& image,const cv::Mat& normalized,int angle) {
        auto x=rotate_image(image,angle),n=rotate_image(normalized,angle);
        cv::Mat H=l2(h->extract_features(x)),F=l2(fp.project(f->extract_features(x)));
        cv::Mat N=l2(h->extract_features(n)),NF=l2(nfp.project(f->extract_features(n)));
        cv::Mat R=morphology(x);
        for(int i=0;i<95;++i)R.at<float>(0,i)=std::clamp((R.at<float>(0,i)-mean.at<float>(0,i))/std.at<float>(0,i),-5.f,5.f);
        cv::Mat original=l2(cat({H,F})/std::sqrt(2.0));
        cv::Mat complete=l2(cat({original,N*fusion_weights[0],l2(R)*fusion_weights[1]}));
        cv::Mat extended=l2(cat({l2(complete),NF*fusion_weights[2]}));
        CV_Assert(extended.cols==8287 && cv::checkRange(extended));return extended;
    }
    cv::Mat margins(const cv::Mat& X) {
        cv::Mat K;cv::gemm(X,sv,-2,cv::Mat(),0,K,cv::GEMM_2_T);
        double gamma=svm->getGamma();
        for(int i=0;i<K.rows;++i) {
            float norm=float(X.row(i).dot(X.row(i)));float* row=K.ptr<float>(i);
            for(int j=0;j<K.cols;++j)row[j]=float(-gamma*std::max(0.f,row[j]+svnorm.at<float>(0,j)+norm));
        }
        cv::exp(K,K);
        cv::Mat result(K.rows,105,CV_64F);
        for(int i=0;i<K.rows;++i)for(int j=0;j<105;++j){
            const float* k=K.ptr<float>(i);const double* a=alphas[j].ptr<double>();const int* idx=indices[j].ptr<int>();double sum=-rho[j];
            for(size_t l=0;l<alphas[j].total();++l)sum+=k[idx[l]]*a[l];result.at<double>(i,j)=sum;
        }
        CV_Assert(cv::checkRange(result));return result;
    }
};
}

cv::Mat fsiv_predict_extended(const Dataset& dataset,const std::string& model) {
    TempDir tmp; std::cout<<"Unpacking single-file model...\n";unpack(model,tmp.path);
    Model m(tmp.path);
    cv::Mat predictions(int(dataset.size()),1,CV_32S);
    int mismatches=0;
    constexpr int batch=64;
    for(int start=0;start<int(dataset.size());start+=batch) {
        int count=std::min(batch,int(dataset.size())-start);
        std::vector<cv::Mat> imgs,norms;
        for(int i=0;i<count;++i){auto img=dataset.get_sample(start+i);CV_Assert(img.type()==CV_8U && img.size()==cv::Size(128,128));imgs.push_back(img);norms.push_back(normalize_image(img));}
        cv::Mat total=cv::Mat::zeros(count,105,CV_64F);
        for(int a=0;a<4;++a){
            cv::Mat X(count,8287,CV_32F);
            for(int i=0;i<count;++i)m.features(imgs[i],norms[i],a).copyTo(X.row(i));
            cv::Mat margins=m.margins(X);total+=m.weights[a]*margins;
            if(a==0){cv::Mat native;m.svm->predict(X,native);for(int i=0;i<count;++i){std::array<int,15> votes{};int k=0;for(int u=0;u<15;++u)for(int v=u+1;v<15;++v)++votes[margins.at<double>(i,k++)>0?u:v];int p=int(std::max_element(votes.begin(),votes.end())-votes.begin());if(p!=int(native.at<float>(i)))++mismatches;}}
        }
        for(int i=0;i<count;++i){std::array<int,15> votes{};int k=0;for(int u=0;u<15;++u)for(int v=u+1;v<15;++v)++votes[total.at<double>(i,k++)>0?u:v];predictions.at<int>(start+i)=int(std::max_element(votes.begin(),votes.end())-votes.begin());}
        std::cout<<"Predictions: "<<start+count<<"/"<<dataset.size()<<std::endl;
    }
    std::cout<<"Single-orientation OpenCV mismatches: "<<mismatches<<std::endl;
    if(mismatches)throw std::runtime_error("Native SVM margin check failed");
    return predictions;
}
