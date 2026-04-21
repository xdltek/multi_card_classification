#pragma once

#include <stdio.h>
#include <string>

#include "Infer.h"
#include "logging.h"
#include <iostream>

class Int8EntropyCalibrator : public infer1::IInt8EntropyCalibrator2 {
private:
    int batch_size_ = 10;
    std::vector<std::string> input_file_paths_;
    void *cache_buf_ = nullptr;
    int w_ = 0;
    int h_ = 0;
    int c_ = 0;
    std::string calibration_table_file_path_;
    std::string model_file_name_;

public:
    Int8EntropyCalibrator();

    ~Int8EntropyCalibrator() override;

    int getBatchSize() const override {
        return batch_size_;
    }

    bool getBatch(void **bindings, const char **names, int nbBindings) ORTNOEXCEPT override;

    const void* readCalibrationCache(std::size_t& length) ORTNOEXCEPT override;

    void writeCalibrationCache(const void *ptr, std::size_t length) ORTNOEXCEPT override;
};
