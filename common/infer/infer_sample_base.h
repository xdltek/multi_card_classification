#pragma once

#include "Infer.h"
#include "argsParser.h"
#include "rpp_buffer_manager.h"
#include <memory>

using namespace infer1;
class SampleModel
{
public:
    explicit SampleModel(const samplesCommon::ModelSampleParams& params)
            : mParams(params)
            , mEngine(nullptr), mInputDataType(DataType::kFLOAT)
    {
    }

    //!
    //! \brief Function builds the network engine
    //!
    bool build();

    //!
    //! \brief Runs the TensorRT inference engine for this sample
    //!
    bool infer();

    bool teardown() { return true; }

public:
    samplesCommon::ModelSampleParams mParams; //!< The parameters for the sample.

    std::map<std::string, std::string> mInOut; //!< Input and output mapping of the network

    infer1::DataType mInputDataType; //!< The data type of the input to the network

    infer1::Dims mInputDims; //!< The dimensions of the input to the network

    infer1::Dims mOutputDims; //!< The dimensions of the output to the network

    int mNumber{5};             //!< The number to classify
    std::vector<std::string> mReferenceVector; //!< Cached reference book
    std::vector<std::string> image_file_names_; //!< available image file names
private:
    void getInputOutputNames(); //!< Populates input and output mapping of the network

    std::shared_ptr<infer1::IEngine> mEngine; //!< The TensorRT engine used to run the network


    bool warmup_ {false};

    //!
    //! \brief Classifies digits and compare_and_show_mse result
    //!
    virtual bool PostProcess(const samplesCommon::RppBufferManager& buffers) = 0;

    //!
    //! \brief Reads the ppm input image, preprocesses, and stores the result in a managed buffer
    //!
    virtual bool PreProcess(const samplesCommon::RppBufferManager& buffers) = 0;

    //!
    //! \brief Reads the ppm input image, preprocesses, and stores the result in a managed buffer
    //!
    void loadImageFileNames(const std::string& folder_name);
};