/**
 * @file main.cpp
 * @brief Multi-card image classification demo entry point. See ../README.md for full workflow and runtime notes.
 */

#include "argparse/argparse.hpp"
#include "rpp_runtime.h"
#include "rpp_drv_api.h"

#include "logger.h"
#include "Infer.h"
#include "OnnxParser.h"
#include "parser_api.h"
#include "sampleCommon.h"
#include "shutdown_signal.h"
#include "utils.hpp"
// #include "rpp_perf.h"

#include "core/session/onnxruntime_cxx_api.h"
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <unistd.h>

namespace {

struct ModelIO {
    std::string model_path;
    size_t input_data_byte_size{0};
    size_t output_data_byte_size{0};
    std::vector<int64_t> input_shape;
    size_t output_class_count{0};
};

struct InferenceItem {
    std::string relative_path;
    std::string absolute_path;
    std::string expected_label;
    std::vector<float> host_data;
};

struct TopPrediction {
    int rank{0};
    int class_index{-1};
    float score{0.0f};
    std::string label;
};

struct InferenceReportItem {
    size_t request_index{0};
    int worker_index{-1};
    int device_id{-1};
    std::string image_relative_path;
    std::string expected_label;
    bool has_expected_label{false};
    bool top1_match{false};
    bool top5_match{false};
    double latency_ms{0.0};
    std::vector<TopPrediction> top_predictions;
};

struct DevicePerformance {
    int worker_index{-1};
    int device_id{-1};
    size_t pictures{0};
    double elapsed_sec{0.0};
    double throughput_pps{0.0};
    double average_latency_ms{0.0};
};

/**
 * @brief Convert a string to lowercase for case-insensitive comparisons.
 * @param str Source string to normalize.
 * @return Lowercased copy of the input string.
 */
std::string to_lower(const std::string& str) {
    std::string result = str;
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return result;
}

/**
 * @brief Throw a runtime error when a required condition is not satisfied.
 * @param condition Condition that must evaluate to true.
 * @param message Error message used when the condition fails.
 */
void assertex(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

enum class PreprocessType {
    CAFFE_STYLE,
    CAFFE_STYLE_WITHOUT_CENTER_CROP,
    PYTORCH_STYLE,
    YOLOV8_CLS,
    zfnet,
};

/**
 * @brief Choose the preprocessing policy that matches the ONNX model name.
 * @param model_path ONNX model path used to infer the preprocessing style.
 * @return PreprocessType applied before inference.
 */
PreprocessType get_preprocess_type(const std::string& model_path) {
    std::filesystem::path full_path(model_path);
    std::string file_name = to_lower(full_path.filename().string());

    if (file_name.find("yolo") != std::string::npos) {
        return PreprocessType::YOLOV8_CLS;
    } else if (file_name.find("caffe") != std::string::npos ||
            file_name.find("bvlcalexnet") != std::string::npos ||
            file_name.find("caffenet") != std::string::npos ||
            file_name.find("vgg19-caffe2") != std::string::npos) {
        return PreprocessType::CAFFE_STYLE;
    } else if (file_name.find("inception") != std::string::npos ||
            file_name.find("googlenet") != std::string::npos) {
        return PreprocessType::CAFFE_STYLE_WITHOUT_CENTER_CROP;
    } else if (file_name.find("zfnet") != std::string::npos) {
        return PreprocessType::zfnet;
    }
    return PreprocessType::PYTORCH_STYLE;
}

/**
 * @brief Resize and normalize one image into the tensor layout expected by the model.
 * @param image Input image loaded from disk.
 * @param input_shape Model input tensor shape, expected to be [N, C, H, W].
 * @param type Preprocessing policy selected for the current model.
 * @return Preprocessed floating-point image ready for channel split and tensor packing.
 */
cv::Mat preprocess_image(const cv::Mat& image, const std::vector<int64_t>& input_shape, PreprocessType type) {
    int64_t target_height = input_shape[2];
    int64_t target_width = input_shape[3];

    // Resize the source image to the exact tensor resolution expected by the model.
    cv::Mat resized_image;
    cv::resize(image, resized_image, cv::Size(static_cast<int>(target_width), static_cast<int>(target_height)));

    // Convert to float before applying the model-specific normalization path.
    cv::Mat float_image;
    resized_image.convertTo(float_image, CV_32FC3);

    if (type == PreprocessType::CAFFE_STYLE) {
        cv::Mat channels[3];
        cv::split(float_image, channels);
        channels[0] -= 103.939;
        channels[1] -= 116.779;
        channels[2] -= 123.68;
        cv::merge(channels, 3, float_image);
    } else if (type == PreprocessType::CAFFE_STYLE_WITHOUT_CENTER_CROP) {
        cv::Scalar mean(0.485, 0.456, 0.406);
        float_image = float_image - mean;
    } else if (type == PreprocessType::PYTORCH_STYLE) {
        cv::cvtColor(float_image, float_image, cv::COLOR_BGR2RGB);
        float_image /= 255.0;
        cv::Scalar mean(0.485, 0.456, 0.406);
        cv::Scalar std(0.229, 0.224, 0.225);
        float_image = (float_image - mean) / std;
    } else if (type == PreprocessType::YOLOV8_CLS) {
        cv::cvtColor(float_image, float_image, cv::COLOR_BGR2RGB);
        float_image /= 255.0;
    } else if (type == PreprocessType::zfnet) {
        cv::Mat cvt_;
        cv::cvtColor(image, cvt_, cv::COLOR_BGR2RGB);

        cv::Mat resize_;
        cv::resize(cvt_, resize_, cv::Size(static_cast<int>(target_width), static_cast<int>(target_height)));

        cv::Mat float_image_;
        resize_.convertTo(float_image_, CV_32FC3);

        cv::Scalar mean(104, 117, 123);
        float_image_ = float_image_ - mean;

        return float_image_;
    }

    return float_image;
}

/**
 * @brief Trim leading and trailing whitespace from a string copy.
 * @param s Source string that may contain surrounding whitespace.
 * @return Trimmed copy of the input string.
 */
std::string trim_copy(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

/**
 * @brief Check whether a file extension belongs to a supported image type.
 * @param path Filesystem path whose extension will be inspected.
 * @return True when the path ends with a supported image extension.
 */
bool is_supported_image_extension(const std::filesystem::path& path) {
    const std::string ext = to_lower(path.extension().string());
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png";
}

/**
 * @brief Recursively collect supported image files from the input directory.
 * @param folder Root folder that stores the test images.
 * @return Sorted list of relative image paths under the input folder.
 */
std::vector<std::string> collect_image_files(const std::string& folder) {
    std::vector<std::string> files;
    std::filesystem::path root = std::filesystem::absolute(folder);
    if (!std::filesystem::exists(root) || !std::filesystem::is_directory(root)) {
        return files;
    }

    for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file() || !is_supported_image_extension(entry.path())) {
            continue;
        }

        // Keep relative paths so the same names can be reused in logs, JSON output, and expected labels.
        std::error_code ec;
        std::filesystem::path relative_path = std::filesystem::relative(entry.path(), root, ec);
        files.emplace_back((ec ? entry.path().filename() : relative_path).generic_string());
    }

    std::sort(files.begin(), files.end());
    return files;
}

/**
 * @brief Query how many RPP devices are visible to the runtime.
 * @return Number of available devices, or 0 when the query fails.
 */
int get_available_device_count() {
    int device_count = 0;
    // rtGetDeviceCount: query how many accelerator cards are ready for this process.
    rtError_t status = rtGetDeviceCount(&device_count);
    if (status != rtSuccess) {
        return 0;
    }
    return device_count;
}

/**
 * @brief Load optional expected labels from a CSV file keyed by relative image path.
 * @param file_path CSV file path in the format relative_path,label.
 * @param expected_lookup Output map filled with expected labels for later result checking.
 */
void load_expected_results(const std::string& file_path,
                           std::unordered_map<std::string, std::string>& expected_lookup) {
    expected_lookup.clear();

    if (file_path.empty()) {
        return;
    }

    std::ifstream file(file_path);
    if (!file.is_open()) {
        return;
    }

    std::string line;
    bool first_line = true;
    while (std::getline(file, line)) {
        line = trim_copy(line);
        if (line.empty()) {
            continue;
        }
        if (first_line) {
            first_line = false;
            if (line.rfind("relative_path", 0) == 0) {
                continue;
            }
        }

        std::string::size_type comma_pos = line.find(',');
        if (comma_pos == std::string::npos) {
            continue;
        }

        // Normalize the CSV path so it matches the relative image path format used by the demo.
        const std::string relative_path =
                std::filesystem::path(trim_copy(line.substr(0, comma_pos))).generic_string();
        const std::string label = trim_copy(line.substr(comma_pos + 1));
        if (!relative_path.empty()) {
            expected_lookup[relative_path] = label;
        }
    }
}

/**
 * @brief Build the prepared host-side inference items and cache model I/O metadata.
 * @param onnx_path ONNX model file used to query tensor shapes.
 * @param image_dir Input image root directory.
 * @param relative_image_paths Relative image paths that should be prepared for inference.
 * @param expected_lookup Optional expected labels keyed by relative image path.
 * @param inference_items Output list of prepared images and labels used by worker threads.
 * @param io_info Output model I/O metadata used for buffer allocation and reporting.
 * @return True when all requested images were prepared successfully.
 */
bool prepare_inference_items(const std::string& onnx_path,
                             const std::string& image_dir,
                             const std::vector<std::string>& relative_image_paths,
                             const std::unordered_map<std::string, std::string>& expected_lookup,
                             std::vector<InferenceItem>& inference_items,
                             ModelIO& io_info) {
    inference_items.clear();

    try {
        // Use ONNX Runtime on the host to inspect model tensor shapes before OpenRT execution begins.
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "InferenceItemPreprocess");
        Ort::SessionOptions session_options;
        Ort::Session session(env, onnx_path.c_str(), session_options);

        auto input_shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        if (input_shape.size() != 4) {
            std::cerr << "Invalid input shape. Expected [N, 3, H, W]" << std::endl;
            return false;
        }
        if (input_shape[1] > 0 && input_shape[1] != 3) {
            std::cerr << "Invalid input channels. Expected 3, got " << input_shape[1] << std::endl;
            return false;
        }
        if (input_shape[2] <= 0 || input_shape[3] <= 0) {
            std::cerr << "Dynamic input height/width is not supported for preprocessing" << std::endl;
            return false;
        }

        const size_t plane_size =
                static_cast<size_t>(input_shape[2]) * static_cast<size_t>(input_shape[3]);
        const size_t input_tensor_size = 3 * plane_size;

        auto output_shape = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
        size_t output_tensor_size = 1;
        for (auto dim : output_shape) {
            if (dim > 0) {
                output_tensor_size *= static_cast<size_t>(dim);
            }
        }
        if (output_tensor_size == 0) {
            output_tensor_size = 1;
        }

        io_info.model_path = onnx_path;
        io_info.input_data_byte_size = input_tensor_size * sizeof(float);
        io_info.output_data_byte_size = output_tensor_size * sizeof(float);
        io_info.input_shape = input_shape;
        io_info.output_class_count = output_tensor_size;

        // Reuse the same preprocessing path for every request so workers only do buffer copies and execution.
        PreprocessType preprocess_type = get_preprocess_type(onnx_path);
        const std::filesystem::path image_root = std::filesystem::absolute(image_dir);

        inference_items.reserve(relative_image_paths.size());
        for (const auto& relative_path : relative_image_paths) {
            const std::filesystem::path image_path = image_root / relative_path;
            cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
            if (image.empty()) {
                std::cerr << "Cannot read image: " << image_path.string() << std::endl;
                return false;
            }

            // Preprocess once on the host, then reuse the packed tensor for every scheduled request.
            cv::Mat processed_image = preprocess_image(image, input_shape, preprocess_type);
            cv::Mat channels[3];
            cv::split(processed_image, channels);

            InferenceItem item;
            item.relative_path = relative_path;
            item.absolute_path = image_path.string();
            auto expected_iter = expected_lookup.find(relative_path);
            if (expected_iter != expected_lookup.end()) {
                item.expected_label = expected_iter->second;
            }
            item.host_data.resize(input_tensor_size);

            // Pack the image into contiguous CHW layout so rtMemcpy can move it directly to device DDR.
            for (int channel = 0; channel < 3; ++channel) {
                std::copy(
                        channels[channel].begin<float>(),
                        channels[channel].end<float>(),
                        item.host_data.begin() + static_cast<std::ptrdiff_t>(channel * plane_size));
            }

            inference_items.emplace_back(std::move(item));
        }
    } catch (const std::exception& e) {
        std::cerr << "Failed to preprocess inference items: " << e.what() << std::endl;
        return false;
    }

    return true;
}

/**
 * @brief Load the label list used to decode classification indices into readable names.
 * @param reference_list Output vector filled with label strings.
 * @param file_path Text file path that contains one label per line.
 */
void fill_reference_list(std::vector<std::string>& reference_list,
                         const std::string& file_path) {
    reference_list.clear();

    if (file_path.empty()) {
        return;
    }

    std::ifstream labels_file(file_path);
    if (!labels_file.is_open()) {
        return;
    }

    std::string label;
    while (std::getline(labels_file, label)) {
        reference_list.emplace_back(label);
    }
}

/**
 * @brief Parse the ONNX model and build one reusable OpenRT engine for all worker contexts.
 * @param model_path ONNX model path used to build the engine.
 * @return Shared engine pointer used later to create one execution context per worker.
 */
std::shared_ptr<infer1::IEngine> build_engine_from_onnx(const std::string& model_path) {
    // createInferBuilder: create the OpenRT builder used to parse ONNX and compile the engine.
    std::unique_ptr<infer1::IBuilder> builder {infer1::createInferBuilder(sample::gLogger.getLogger())};
    if (builder == nullptr) {
        std::cerr << "Unable to create builder object." << std::endl;
        return nullptr;
    }

    std::unique_ptr<infer1::INetworkDefinition> network { builder->createNetwork() };
    if (network == nullptr) {
        std::cerr << "Unable to create network object." << std::endl;
        return nullptr;
    }

    std::unique_ptr<infer1::IBuilderConfig> config {builder->createBuilderConfig()};
    if (config == nullptr) {
        std::cerr << "Unable to create config object." << std::endl;
        return nullptr;
    }

    std::unique_ptr<onnxparser::IParser> parser { onnxparser::createParser(*network, sample::gLogger.getLogger()) };
    if (parser == nullptr) {
        std::cerr << "Unable to parse ONNX model file: " << model_path << std::endl;
        return nullptr;
    }
    if (onnx_parser(model_path, builder.get(), network.get(), parser.get()) != 0) {
        return nullptr;
    }

    builder->setMaxBatchSize(1);
    config->setMaxWorkspaceSize(static_cast<size_t>(1_GiB));
    config->setFlag(BuilderFlag::kBF16);

    // buildEngineWithConfig: compile one engine that can later spawn execution contexts on different devices.
    auto engine = std::shared_ptr<infer1::IEngine>(builder->buildEngineWithConfig(*network, *config));
    if (!engine.get()) {
        return nullptr;
    }

    return engine;
}

/**
 * @brief Parse the optional comma-separated device list argument.
 * @param s Raw device list string, for example "0,1,2".
 * @return Parsed list of integer device IDs.
 */
std::vector<int> parse_device_list(const std::string& s) {
    std::vector<int> out;
    if (trim_copy(s).empty()) {
        return out;
    }
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim_copy(item);
        if (item.empty()) {
            continue;
        }
        try {
            size_t pos = 0;
            const long long v = std::stoll(item, &pos, 10);
            if (pos != item.size() || v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max()) {
                throw std::invalid_argument("bad device id");
            }
            out.push_back(static_cast<int>(v));
        } catch (const std::exception&) {
            throw std::runtime_error("invalid integer in --device-list: " + item);
        }
    }
    return out;
}

/**
 * @brief Select the top-k scores from one classification output tensor.
 * @param data Pointer to the output tensor data on the host.
 * @param size Number of classes stored in the output tensor.
 * @param k Number of best predictions to keep.
 * @return List of score/index pairs sorted by descending score.
 */
std::vector<std::pair<float, int>> get_top_k(const float* data, size_t size, int k = 5) {
    if (data == nullptr || size == 0 || k <= 0) {
        return {};
    }

    const size_t top_k_size = std::min<size_t>(size, static_cast<size_t>(k));
    std::vector<std::pair<float, int>> scores;
    scores.reserve(size);
    for (size_t i = 0; i < size; ++i) {
        scores.emplace_back(data[i], static_cast<int>(i));
    }
    std::partial_sort(
            scores.begin(),
            scores.begin() + static_cast<std::ptrdiff_t>(top_k_size),
            scores.end(),
            [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                return a.first > b.first;
            });
    scores.resize(top_k_size);
    return scores;
}

/**
 * @brief Normalize a label string for tolerant expected-label comparison.
 * @param label Raw label text.
 * @return Lowercased alphanumeric label with compacted spaces.
 */
std::string normalize_label(const std::string& label) {
    std::string normalized;
    normalized.reserve(label.size());

    bool previous_was_space = true;
    for (unsigned char ch : label) {
        if (std::isalnum(ch) != 0) {
            normalized.push_back(static_cast<char>(std::tolower(ch)));
            previous_was_space = false;
        } else if (!previous_was_space && !normalized.empty()) {
            normalized.push_back(' ');
            previous_was_space = true;
        }
    }

    if (!normalized.empty() && normalized.back() == ' ') {
        normalized.pop_back();
    }

    return normalized;
}

/**
 * @brief Decide whether a predicted label should count as a match for the expected label.
 * @param expected_label Expected ground-truth label read from the CSV file.
 * @param predicted_label Predicted label decoded from the model output.
 * @return True when the normalized labels overlap closely enough to count as a match.
 */
bool label_matches_expected(const std::string& expected_label, const std::string& predicted_label) {
    const std::string normalized_expected = normalize_label(expected_label);
    const std::string normalized_predicted = normalize_label(predicted_label);
    if (normalized_expected.empty() || normalized_predicted.empty()) {
        return false;
    }

    return normalized_predicted.find(normalized_expected) != std::string::npos ||
           normalized_expected.find(normalized_predicted) != std::string::npos;
}

/**
 * @brief Convert one class index into a readable label for logs and JSON output.
 * @param reference_list Loaded label list, if available.
 * @param class_index Class index returned by the model.
 * @return Label string for the class, or a fallback class_<index> name.
 */
std::string label_for_class(const std::vector<std::string>& reference_list, int class_index) {
    if (class_index >= 0 &&
            static_cast<size_t>(class_index) < reference_list.size() &&
            !reference_list[static_cast<size_t>(class_index)].empty()) {
        return reference_list[static_cast<size_t>(class_index)];
    }
    return "class_" + std::to_string(class_index);
}

/**
 * @brief Decide whether the terminal output should use ANSI color and style sequences.
 * @return True when standard output is a TTY and NO_COLOR is not set.
 */
bool use_ansi_style() {
    static const bool enabled = []() {
        return std::getenv("NO_COLOR") == nullptr && ::isatty(fileno(stdout)) != 0;
    }();
    return enabled;
}

/**
 * @brief Wrap one string with an ANSI escape sequence when styled output is enabled.
 * @param value Plain text value that may be colorized.
 * @param code ANSI escape sequence prefix.
 * @return Styled text when ANSI is enabled, otherwise the original value.
 */
std::string wrap_ansi(const std::string& value, const char* code) {
    if (!use_ansi_style()) {
        return value;
    }

    return std::string(code) + value + "\033[0m";
}

/**
 * @brief Format a heading string with the dashboard heading style.
 * @param value Heading text to format.
 * @return Styled heading string.
 */
std::string style_heading(const std::string& value) {
    return wrap_ansi(value, "\033[1;36m");
}

/**
 * @brief Format a key metric string with the dashboard metric style.
 * @param value Metric text to format.
 * @return Styled metric string.
 */
std::string style_metric(const std::string& value) {
    return wrap_ansi(value, "\033[1;92m");
}

/**
 * @brief Format an accent label string for secondary headings.
 * @param value Accent text to format.
 * @return Styled accent string.
 */
std::string style_accent(const std::string& value) {
    return wrap_ansi(value, "\033[1;96m");
}

/**
 * @brief Format a warning string for non-fatal runtime notices.
 * @param value Warning text to format.
 * @return Styled warning string.
 */
std::string style_warning(const std::string& value) {
    return wrap_ansi(value, "\033[1;33m");
}

/**
 * @brief Format an error string for failure messages.
 * @param value Error text to format.
 * @return Styled error string.
 */
std::string style_error(const std::string& value) {
    return wrap_ansi(value, "\033[1;31m");
}

/**
 * @brief Format a dim string for low-emphasis status output.
 * @param value Status text to format.
 * @return Styled dim string.
 */
std::string style_dim(const std::string& value) {
    return wrap_ansi(value, "\033[2m");
}

/**
 * @brief Format a success string for positive completion messages.
 * @param value Success text to format.
 * @return Styled success string.
 */
std::string style_success(const std::string& value) {
    return wrap_ansi(value, "\033[1;32m");
}

/**
 * @brief Format a floating-point value using a fixed number of decimal places.
 * @param value Numeric value to format.
 * @param precision Number of decimal places to keep.
 * @return Fixed-point string representation of the value.
 */
std::string format_decimal(double value, int precision = 3) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

/**
 * @brief Format a ratio as a percentage string.
 * @param ratio Ratio in the range [0, 1].
 * @param precision Number of decimal places to keep.
 * @return Percentage string for dashboard output.
 */
std::string format_percent(double ratio, int precision = 2) {
    return format_decimal(ratio * 100.0, precision) + "%";
}

/**
 * @brief Join a list of integers into one delimited string.
 * @param values Integer values to join.
 * @param delimiter String inserted between adjacent values.
 * @return Delimited integer list.
 */
std::string join_ints(const std::vector<int>& values, const std::string& delimiter = ",") {
    std::ostringstream oss;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            oss << delimiter;
        }
        oss << values[i];
    }
    return oss.str();
}

/**
 * @brief Build a simple ASCII utilization bar for the per-device dashboard.
 * @param ratio Relative utilization ratio in the range [0, 1].
 * @param width Character width of the generated bar.
 * @return ASCII bar string for the requested ratio.
 */
std::string make_bar(double ratio, size_t width = 24) {
    ratio = std::clamp(ratio, 0.0, 1.0);
    const size_t filled = static_cast<size_t>(ratio * static_cast<double>(width) + 0.5);
    return "[" + std::string(filled, '=') + std::string(width - filled, '.') + "]";
}

/**
 * @brief Print a horizontal separator line in the terminal dashboard.
 * @param ch Character used to build the separator line.
 * @param width Width of the separator line in characters.
 */
void print_rule(char ch = '=', size_t width = 78) {
    std::cout << std::string(width, ch) << std::endl;
}

/**
 * @brief Print one titled dashboard section with an optional subtitle.
 * @param title Primary section title.
 * @param subtitle Optional one-line description shown below the title.
 */
void print_section_title(const std::string& title, const std::string& subtitle = std::string()) {
    print_rule('=');
    std::cout << style_heading(title) << std::endl;
    if (!subtitle.empty()) {
        std::cout << style_dim(subtitle) << std::endl;
    }
    print_rule('-');
}

/**
 * @brief Print one aligned key/value row in the run configuration panel.
 * @param label Left-hand label text.
 * @param value Right-hand value text.
 * @param label_width Alignment width used for the label column.
 */
void print_key_value_row(const std::string& label, const std::string& value, size_t label_width = 18) {
    const auto old_flags = std::cout.flags();
    std::cout << "  " << std::left << std::setw(static_cast<int>(label_width)) << label
              << " : " << value << std::endl;
    std::cout.flags(old_flags);
}

/**
 * @brief Print one highlighted metric row in the performance dashboard.
 * @param label Metric label shown in brackets.
 * @param value Metric value shown with emphasis.
 * @param detail Optional explanatory detail shown with dim styling.
 */
void print_metric_row(const std::string& label, const std::string& value, const std::string& detail = std::string()) {
    const auto old_flags = std::cout.flags();
    std::cout << "  " << std::left << std::setw(16) << ("[" + label + "]")
              << " " << style_metric(value);
    if (!detail.empty()) {
        std::cout << "   " << style_dim(detail);
    }
    std::cout << std::endl;
    std::cout.flags(old_flags);
}

/**
 * @brief Print the top-level run configuration before inference begins.
 * @param onnx_path Model file path.
 * @param image_dir Input image directory.
 * @param discovered_image_count Number of images discovered under the input directory.
 * @param prepared_image_count Number of unique images prepared for this run.
 * @param total_requests Total number of scheduled inference requests.
 * @param resolved_device_ids Final device ID list used by the demo.
 * @param io_info Prepared model I/O metadata.
 * @param check_result Whether expected-label checking is enabled.
 * @param expected_count Number of expected labels loaded from CSV.
 * @param label_count Number of labels loaded from the reference label file.
 * @param output_json_path JSON report output path.
 * @param dispatch_policy Human-readable dispatch policy name.
 */
void print_run_configuration(const std::string& onnx_path,
                             const std::string& image_dir,
                             size_t discovered_image_count,
                             size_t prepared_image_count,
                             size_t total_requests,
                             const std::vector<int>& resolved_device_ids,
                             const ModelIO& io_info,
                             bool check_result,
                             size_t expected_count,
                             size_t label_count,
                             const std::string& output_json_path,
                             const std::string& dispatch_policy) {
    // Show the workload and runtime inputs before the worker threads start using device resources.
    print_section_title(
            "XDL MULTI-CARD INFERENCE // RUN CONFIG",
            "Classification inference across multiple devices with structured result capture");
    print_key_value_row("Model", onnx_path);
    print_key_value_row("Image Root", image_dir);
    print_key_value_row(
            "Tensor Layout",
            io_info.input_shape.empty()
                    ? "unknown"
                    : ("[" + [&]() {
                        std::ostringstream oss;
                        for (size_t i = 0; i < io_info.input_shape.size(); ++i) {
                            if (i > 0) {
                                oss << " x ";
                            }
                            oss << io_info.input_shape[i];
                        }
                        return oss.str();
                    }() + "]"));
    print_key_value_row("Output Classes", std::to_string(io_info.output_class_count));
    print_key_value_row(
            "Workload",
            std::to_string(discovered_image_count) + " discovered / " +
                    std::to_string(prepared_image_count) + " prepared / " +
                    std::to_string(total_requests) + " requests");
    print_key_value_row(
            "Devices",
            join_ints(resolved_device_ids) + " (" + std::to_string(resolved_device_ids.size()) + " active)");
    print_key_value_row("Dispatch", dispatch_policy);
    print_key_value_row("Result Check", check_result ? style_success("ENABLED") : style_dim("DISABLED"));
    print_key_value_row("Expected Labels", std::to_string(expected_count) + " loaded");
    print_key_value_row("Reference Labels", std::to_string(label_count) + " loaded");
    print_key_value_row("JSON Report", output_json_path);
    print_rule('=');
}

/**
 * @brief Print one per-device throughput table for the completed run.
 * @param device_performance Per-device pictures, elapsed time, throughput, and latency.
 */
void print_device_breakdown(const std::vector<DevicePerformance>& device_performance) {
    std::cout << style_accent("DEVICE BREAKDOWN") << std::endl;

    // Use the fastest device as the bar scale reference for the dashboard.
    double max_throughput = 0.0;
    for (const auto& device : device_performance) {
        max_throughput = std::max(max_throughput, device.throughput_pps);
    }

    // Print each worker's request count, throughput, latency, and relative bar in one row.
    for (const auto& device : device_performance) {
        const double ratio = (max_throughput > 0.0) ? (device.throughput_pps / max_throughput) : 0.0;
        const std::string throughput = format_decimal(device.throughput_pps) + " img/s";
        const std::string latency = format_decimal(device.average_latency_ms) + " ms";
        std::cout << "  dev " << std::setw(2) << device.device_id
                  << " | worker " << std::setw(2) << device.worker_index
                  << " | " << make_bar(ratio)
                  << " | " << std::setw(8) << device.pictures << " req"
                  << " | " << std::setw(14)
                  << ((device.throughput_pps == max_throughput && max_throughput > 0.0)
                              ? style_metric(throughput)
                              : throughput)
                  << " | " << std::setw(10) << latency
                  << " | " << format_decimal(device.elapsed_sec) << " s"
                  << std::endl;
    }
}

/**
 * @brief Print the aggregate performance summary after all workers finish.
 * @param elapsed_ms Wall-clock runtime in milliseconds.
 * @param all_devices_elapsed_sec Wall-clock runtime in seconds.
 * @param total_pictures Total number of completed requests.
 * @param device_count_to_use Number of active devices in the run.
 * @param aggregate_pps Aggregate throughput across all devices.
 * @param average_latency_ms Average per-request latency across the run.
 * @param device_performance Per-device throughput and latency summary.
 * @param expected_label_count Number of requests that had expected labels for accuracy checking.
 * @param top1_hits Number of top-1 matches.
 * @param top5_hits Number of top-5 matches.
 */
void print_performance_dashboard(long long elapsed_ms,
                                 double all_devices_elapsed_sec,
                                 size_t total_pictures,
                                 size_t device_count_to_use,
                                 double aggregate_pps,
                                 double average_latency_ms,
                                 const std::vector<DevicePerformance>& device_performance,
                                 size_t expected_label_count,
                                 size_t top1_hits,
                                 size_t top5_hits) {
    // Summarize the completed run before printing the per-device utilization table.
    print_section_title(
            "PERFORMANCE DASHBOARD",
            "High-signal run summary with aggregate throughput, latency, and device-level distribution");

    print_metric_row(
            "THROUGHPUT",
            format_decimal(aggregate_pps) + " img/s",
            std::to_string(total_pictures) + " completed requests across " +
                    std::to_string(device_count_to_use) + " devices");
    print_metric_row(
            "LATENCY",
            format_decimal(average_latency_ms) + " ms",
            "average per inference request");
    print_metric_row(
            "WALL CLOCK",
            std::to_string(elapsed_ms) + " ms",
            format_decimal(all_devices_elapsed_sec) + " s end-to-end");

    if (expected_label_count > 0) {
        print_metric_row(
                "TOP-1",
                std::to_string(top1_hits) + "/" + std::to_string(expected_label_count),
                format_percent(static_cast<double>(top1_hits) / static_cast<double>(expected_label_count)));
        print_metric_row(
                "TOP-5",
                std::to_string(top5_hits) + "/" + std::to_string(expected_label_count),
                format_percent(static_cast<double>(top5_hits) / static_cast<double>(expected_label_count)));
    } else {
        print_metric_row("TOP-K", "N/A", "expected labels unavailable in this run");
    }

    std::cout << std::endl;
    print_device_breakdown(device_performance);
    print_rule('=');
}

/**
 * @brief Build a compact worker/device prefix used in thread status messages.
 * @param worker_index Logical worker index used by the host application.
 * @param rt_device Physical device ID selected for that worker.
 * @return Prefix string such as [worker 00 | device 03].
 */
std::string worker_prefix(int worker_index, int rt_device) {
    std::ostringstream oss;
    oss << "[worker " << std::setw(2) << std::setfill('0') << worker_index
        << " | device " << std::setw(2) << std::setfill('0') << rt_device << "]";
    return oss.str();
}

/**
 * @brief Evenly distribute request indices across all worker threads.
 * @param total_requests Total number of inference requests in this run.
 * @param worker_count Number of worker threads that should receive work.
 * @return Per-worker request index lists using round-robin assignment.
 */
std::vector<std::vector<size_t>> build_balanced_dispatch_plan(size_t total_requests, size_t worker_count) {
    std::vector<std::vector<size_t>> assignments(worker_count);
    if (worker_count == 0) {
        return assignments;
    }

    for (size_t request_index = 0; request_index < total_requests; ++request_index) {
        assignments[request_index % worker_count].push_back(request_index);
    }

    return assignments;
}

/**
 * @brief Execute one OpenRT context while converting runtime failures into readable strings.
 * @param context Execution context that will run one inference.
 * @param bindings Input/output buffer bindings passed to OpenRT.
 * @param error_message Output string filled when execution fails or throws.
 * @return True when execution succeeds.
 */
bool execute_context_safely(infer1::IExecutionContext& context,
                            void** bindings,
                            std::string& error_message) {
    try {
        if (!context.execute(1, bindings)) {
            error_message = "execute returned false";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        error_message = e.what();
        return false;
    } catch (int error_code) {
        error_message = "execute threw int error code " + std::to_string(error_code);
        return false;
    } catch (...) {
        error_message = "execute threw an unknown exception";
        return false;
    }
}

/**
 * @brief Write one indentation prefix into the JSON output stream.
 * @param os Output stream used to write the JSON report.
 * @param indent_level Logical indentation level in two-space units.
 */
void write_indent(std::ostream& os, int indent_level) {
    os << std::string(static_cast<size_t>(indent_level) * 2, ' ');
}

/**
 * @brief Write one JSON-escaped string value into the report stream.
 * @param os Output stream used to write the JSON report.
 * @param value Raw string value that needs JSON escaping.
 */
void write_json_string(std::ostream& os, const std::string& value) {
    os << '"';
    for (unsigned char ch : value) {
        switch (ch) {
        case '\\':
            os << "\\\\";
            break;
        case '"':
            os << "\\\"";
            break;
        case '\b':
            os << "\\b";
            break;
        case '\f':
            os << "\\f";
            break;
        case '\n':
            os << "\\n";
            break;
        case '\r':
            os << "\\r";
            break;
        case '\t':
            os << "\\t";
            break;
        default:
            if (ch < 0x20) {
                const auto old_flags = os.flags();
                const auto old_fill = os.fill();
                os << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(ch);
                os.flags(old_flags);
                os.fill(old_fill);
            } else {
                os << static_cast<char>(ch);
            }
            break;
        }
    }
    os << '"';
}

/**
 * @brief Write the structured JSON report that captures workload, performance, accuracy, and per-request output.
 * @param output_json_path Target JSON file path.
 * @param onnx_path ONNX model path used for the run.
 * @param image_dir Input image directory.
 * @param labels_path Reference label file path.
 * @param expected_result_path Expected label CSV path, if available.
 * @param io_info Model I/O metadata used during the run.
 * @param resolved_device_ids Final device ID list used by the run.
 * @param device_performance Per-device throughput and latency summary.
 * @param prepared_image_count Number of unique images prepared for inference.
 * @param total_requests Total number of scheduled inference requests.
 * @param wall_clock_ms Wall-clock runtime in milliseconds.
 * @param wall_clock_sec Wall-clock runtime in seconds.
 * @param aggregate_pps Aggregate throughput across all devices.
 * @param average_latency_ms Average per-request latency across the run.
 * @param expected_label_count Number of requests that had expected labels.
 * @param top1_hits Number of top-1 matches.
 * @param top5_hits Number of top-5 matches.
 * @param inference_results Per-request inference results written into the JSON report.
 * @return True when the JSON report is written successfully.
 */
bool write_json_report(const std::string& output_json_path,
                       const std::string& onnx_path,
                       const std::string& image_dir,
                       const std::string& labels_path,
                       const std::string& expected_result_path,
                       const ModelIO& io_info,
                       const std::vector<int>& resolved_device_ids,
                       const std::vector<DevicePerformance>& device_performance,
                       size_t prepared_image_count,
                       size_t total_requests,
                       long long wall_clock_ms,
                       double wall_clock_sec,
                       double aggregate_pps,
                       double average_latency_ms,
                       size_t expected_label_count,
                       size_t top1_hits,
                       size_t top5_hits,
                       const std::vector<InferenceReportItem>& inference_results) {
    try {
        // Create the parent folder on demand so the report path can point to a new directory.
        const std::filesystem::path output_path(output_json_path);
        const std::filesystem::path parent = output_path.parent_path();
        if (!parent.empty()) {
            std::filesystem::create_directories(parent);
        }

        std::ofstream json_file(output_json_path);
        if (!json_file.is_open()) {
            return false;
        }

        // Emit one self-contained report that captures model info, workload, performance, accuracy, and predictions.
        json_file << std::fixed << std::setprecision(6);
        json_file << "{\n";

        write_indent(json_file, 1);
        json_file << "\"model\": {\n";
        write_indent(json_file, 2);
        json_file << "\"onnx_path\": ";
        write_json_string(json_file, onnx_path);
        json_file << ",\n";
        write_indent(json_file, 2);
        json_file << "\"labels_path\": ";
        write_json_string(json_file, labels_path);
        json_file << ",\n";
        write_indent(json_file, 2);
        json_file << "\"expected_result_path\": ";
        write_json_string(json_file, expected_result_path);
        json_file << ",\n";
        write_indent(json_file, 2);
        json_file << "\"input_shape\": [";
        for (size_t i = 0; i < io_info.input_shape.size(); ++i) {
            if (i > 0) {
                json_file << ", ";
            }
            json_file << io_info.input_shape[i];
        }
        json_file << "],\n";
        write_indent(json_file, 2);
        json_file << "\"input_tensor_bytes\": " << io_info.input_data_byte_size << ",\n";
        write_indent(json_file, 2);
        json_file << "\"output_tensor_bytes\": " << io_info.output_data_byte_size << ",\n";
        write_indent(json_file, 2);
        json_file << "\"output_class_count\": " << io_info.output_class_count << "\n";
        write_indent(json_file, 1);
        json_file << "},\n";

        write_indent(json_file, 1);
        json_file << "\"workload\": {\n";
        write_indent(json_file, 2);
        json_file << "\"image_dir\": ";
        write_json_string(json_file, image_dir);
        json_file << ",\n";
        write_indent(json_file, 2);
        json_file << "\"prepared_image_count\": " << prepared_image_count << ",\n";
        write_indent(json_file, 2);
        json_file << "\"total_inference_requests\": " << total_requests << ",\n";
        write_indent(json_file, 2);
        json_file << "\"device_count\": " << resolved_device_ids.size() << ",\n";
        write_indent(json_file, 2);
        json_file << "\"device_ids\": [";
        for (size_t i = 0; i < resolved_device_ids.size(); ++i) {
            if (i > 0) {
                json_file << ", ";
            }
            json_file << resolved_device_ids[i];
        }
        json_file << "]\n";
        write_indent(json_file, 1);
        json_file << "},\n";

        write_indent(json_file, 1);
        json_file << "\"performance\": {\n";
        write_indent(json_file, 2);
        json_file << "\"wall_clock_ms\": " << wall_clock_ms << ",\n";
        write_indent(json_file, 2);
        json_file << "\"wall_clock_sec\": " << wall_clock_sec << ",\n";
        write_indent(json_file, 2);
        json_file << "\"aggregate_pictures_per_sec\": " << aggregate_pps << ",\n";
        write_indent(json_file, 2);
        json_file << "\"average_request_latency_ms\": " << average_latency_ms << ",\n";
        write_indent(json_file, 2);
        json_file << "\"per_device\": [\n";
        for (size_t i = 0; i < device_performance.size(); ++i) {
            const auto& device = device_performance[i];
            write_indent(json_file, 3);
            json_file << "{\n";
            write_indent(json_file, 4);
            json_file << "\"worker_index\": " << device.worker_index << ",\n";
            write_indent(json_file, 4);
            json_file << "\"device_id\": " << device.device_id << ",\n";
            write_indent(json_file, 4);
            json_file << "\"pictures\": " << device.pictures << ",\n";
            write_indent(json_file, 4);
            json_file << "\"elapsed_sec\": " << device.elapsed_sec << ",\n";
            write_indent(json_file, 4);
            json_file << "\"pictures_per_sec\": " << device.throughput_pps << ",\n";
            write_indent(json_file, 4);
            json_file << "\"average_latency_ms\": " << device.average_latency_ms << "\n";
            write_indent(json_file, 3);
            json_file << "}";
            if (i + 1 < device_performance.size()) {
                json_file << ",";
            }
            json_file << "\n";
        }
        write_indent(json_file, 2);
        json_file << "]\n";
        write_indent(json_file, 1);
        json_file << "},\n";

        write_indent(json_file, 1);
        json_file << "\"accuracy\": {\n";
        write_indent(json_file, 2);
        json_file << "\"expected_label_count\": " << expected_label_count << ",\n";
        write_indent(json_file, 2);
        json_file << "\"top1_hits\": " << top1_hits << ",\n";
        write_indent(json_file, 2);
        json_file << "\"top5_hits\": " << top5_hits << ",\n";
        write_indent(json_file, 2);
        json_file << "\"top1_accuracy\": ";
        if (expected_label_count == 0) {
            json_file << "null";
        } else {
            json_file << (static_cast<double>(top1_hits) / static_cast<double>(expected_label_count));
        }
        json_file << ",\n";
        write_indent(json_file, 2);
        json_file << "\"top5_accuracy\": ";
        if (expected_label_count == 0) {
            json_file << "null";
        } else {
            json_file << (static_cast<double>(top5_hits) / static_cast<double>(expected_label_count));
        }
        json_file << "\n";
        write_indent(json_file, 1);
        json_file << "},\n";

        write_indent(json_file, 1);
        json_file << "\"results\": [\n";
        for (size_t i = 0; i < inference_results.size(); ++i) {
            const auto& result = inference_results[i];
            write_indent(json_file, 2);
            json_file << "{\n";
            write_indent(json_file, 3);
            json_file << "\"request_index\": " << result.request_index << ",\n";
            write_indent(json_file, 3);
            json_file << "\"worker_index\": " << result.worker_index << ",\n";
            write_indent(json_file, 3);
            json_file << "\"device_id\": " << result.device_id << ",\n";
            write_indent(json_file, 3);
            json_file << "\"image_relative_path\": ";
            write_json_string(json_file, result.image_relative_path);
            json_file << ",\n";
            write_indent(json_file, 3);
            json_file << "\"expected_label\": ";
            write_json_string(json_file, result.expected_label);
            json_file << ",\n";
            write_indent(json_file, 3);
            json_file << "\"has_expected_label\": " << (result.has_expected_label ? "true" : "false") << ",\n";
            write_indent(json_file, 3);
            json_file << "\"top1_match\": " << (result.top1_match ? "true" : "false") << ",\n";
            write_indent(json_file, 3);
            json_file << "\"top5_match\": " << (result.top5_match ? "true" : "false") << ",\n";
            write_indent(json_file, 3);
            json_file << "\"latency_ms\": " << result.latency_ms << ",\n";
            write_indent(json_file, 3);
            json_file << "\"top_k\": [\n";
            for (size_t k = 0; k < result.top_predictions.size(); ++k) {
                const auto& prediction = result.top_predictions[k];
                write_indent(json_file, 4);
                json_file << "{\n";
                write_indent(json_file, 5);
                json_file << "\"rank\": " << prediction.rank << ",\n";
                write_indent(json_file, 5);
                json_file << "\"class_index\": " << prediction.class_index << ",\n";
                write_indent(json_file, 5);
                json_file << "\"label\": ";
                write_json_string(json_file, prediction.label);
                json_file << ",\n";
                write_indent(json_file, 5);
                json_file << "\"score\": " << prediction.score << "\n";
                write_indent(json_file, 4);
                json_file << "}";
                if (k + 1 < result.top_predictions.size()) {
                    json_file << ",";
                }
                json_file << "\n";
            }
            write_indent(json_file, 3);
            json_file << "]\n";
            write_indent(json_file, 2);
            json_file << "}";
            if (i + 1 < inference_results.size()) {
                json_file << ",";
            }
            json_file << "\n";
        }
        write_indent(json_file, 1);
        json_file << "]\n";

        json_file << "}\n";
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace

/**
 * @brief Parse arguments, prepare host inputs, execute balanced multi-card inference, and export the JSON report.
 * @param argc Number of command-line arguments.
 * @param argv Command-line argument array.
 * @return EXIT_SUCCESS on success, otherwise EXIT_FAILURE.
 */
int main(int argc, char* argv[]) {
    // Install signal handlers so the demo exits cleanly when the user interrupts the process.
    sandbox_shutdown::install_signal_handlers();
    argparse::ArgumentParser program(
            "multi card demo: multi-device image classification inference with top-k and json report output",
            "0.2",
            argparse::default_arguments::help);

    program.add_argument("-o", "--onnx")
            .default_value(std::string("resnet50"))
            .help("path of onnx classification model file.");
    program.add_argument("-i", "--image-dir")
            .default_value(std::string("images"))
            .help("path of test image folder.");
    program.add_argument("-n", "--image-count")
            .default_value(0LL)
            .help("number of inference requests to run; 0 means each discovered image is processed once")
            .scan<'i', long long>();
    program.add_argument("-d", "--device-count")
            .default_value(0)
            .help("device count, 0 means use all available devices")
            .scan<'i', int>();
    program.add_argument("--device-list")
            .default_value(std::string())
            .help("comma-separated device indices (e.g. 1,2,6); if empty, use sequential devices 0..N-1");
    program.add_argument("-l", "--labels")
            .default_value(std::string("reference_labels.txt"))
            .help("path of classification labels file used for top-k decoding");
    program.add_argument("-j", "--output-json")
            .default_value(std::string("inference_result.json"))
            .help("path of output json report file");
    program.add_argument("-c", "--check_result")
            .help("check inference results against --expected-result and print mismatches to console")
            .default_value(false)
            .implicit_value(true);
    program.add_argument("-e", "--expected-result")
            .default_value(std::string("expected_result.txt"))
            .help("optional csv file with expected labels in the form relative_path,label");
    program.add_argument("-v", "--verbose")
            .help("show verbose log")
            .default_value(false)
            .implicit_value(true);

    // Rebuild the argv vector so argparse can handle the sample helper preprocessing.
    auto preprocessed_arguments = preprocess_args(argc, argv);
    std::vector<const char*> fixed_arguments;
    to_char_argument_vector(preprocessed_arguments, argv, fixed_arguments);
    try {
        program.parse_args(static_cast<int>(fixed_arguments.size()), fixed_arguments.data());
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program << std::endl;
        return EXIT_FAILURE;
    }

    // Resolve the user-facing runtime inputs before checking files and devices.
    std::string onnx_path = expand_user_path(program.get<std::string>("--onnx"));
    std::string image_dir = expand_user_path(program.get<std::string>("--image-dir"));
    std::string labels_path = expand_user_path(program.get<std::string>("--labels"));
    std::string output_json_path = expand_user_path(program.get<std::string>("--output-json"));
    std::string expected_result_path = expand_user_path(program.get<std::string>("--expected-result"));
    long long requested_image_count = program.get<long long>("--image-count");
    int requested_device_count = program.get<int>("--device-count");
    bool check_result = program["--check_result"] == true;
    std::string device_list_str = program.get<std::string>("--device-list");

    std::vector<int> requested_device_ids;
    try {
        requested_device_ids = parse_device_list(device_list_str);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    // Configure the OpenRT log level before engine creation.
    if (program["--verbose"] == true) {
        sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kVERBOSE);
    } else {
        sample::gLogger.setReportableSeverity(infer1::ILogger::Severity::kERROR);
    }

    if (requested_device_count < 0) {
        std::cerr << "device count must be >= 0" << std::endl;
        return EXIT_FAILURE;
    }
    if (requested_image_count < 0) {
        requested_image_count = 0;
    }

    // Resolve the ONNX filename and validate that the model file exists.
    if (onnx_path.find('.') == std::string::npos && !samplesCommon::file_exists(onnx_path)) {
        const std::string with_ext = onnx_path + ".onnx";
        if (samplesCommon::file_exists(with_ext)) {
            onnx_path = with_ext;
        }
    }
    if (!samplesCommon::file_exists(onnx_path)) {
        std::cerr << "cannot find onnx model file, path: " << onnx_path << std::endl;
        return EXIT_FAILURE;
    }

    // Discover the image workload from the input directory before distributing work across devices.
    std::vector<std::string> image_files = collect_image_files(image_dir);
    if (image_files.empty()) {
        std::cerr << "no images found in image folder: " << image_dir << std::endl;
        return EXIT_FAILURE;
    }

    // Resolve the final device list from either --device-list or --device-count.
    int available_device_count = get_available_device_count();
    int device_count_to_use = requested_device_count;

    if (!requested_device_ids.empty()) {
        if (requested_device_count > 0 &&
                static_cast<int>(requested_device_ids.size()) != requested_device_count) {
            std::cerr << "--device-count (" << requested_device_count
                      << ") must equal --device-list length (" << requested_device_ids.size()
                      << "), or use --device-count 0" << std::endl;
            return EXIT_FAILURE;
        }
        for (int id : requested_device_ids) {
            if (available_device_count <= 0 || id < 0 || id >= available_device_count) {
                std::cerr << "invalid device id " << id << " in --device-list (valid: 0.."
                          << std::max(0, available_device_count - 1) << ")" << std::endl;
                return EXIT_FAILURE;
            }
        }
        device_count_to_use = static_cast<int>(requested_device_ids.size());
    } else {
        if (requested_device_count > 0 && requested_device_count > available_device_count) {
            std::cerr << "requested device count (" << requested_device_count
                      << ") exceeds available device count (" << available_device_count << ")" << std::endl;
            return EXIT_FAILURE;
        }
        if (device_count_to_use <= 0) {
            device_count_to_use = available_device_count;
        }
        if (available_device_count > 0 && device_count_to_use > available_device_count) {
            device_count_to_use = available_device_count;
        }
    }

    if (device_count_to_use <= 0) {
        std::cerr << "no available devices found" << std::endl;
        return EXIT_FAILURE;
    }

    // Materialize the final device ID list that will be shown in the dashboard and used by workers.
    std::vector<int> resolved_device_ids;
    if (!requested_device_ids.empty()) {
        resolved_device_ids = requested_device_ids;
    } else {
        resolved_device_ids.reserve(static_cast<size_t>(device_count_to_use));
        for (int i = 0; i < device_count_to_use; ++i) {
            resolved_device_ids.push_back(i);
        }
    }

    size_t prepared_image_count = image_files.size();
    if (requested_image_count > 0) {
        prepared_image_count = std::min(prepared_image_count, static_cast<size_t>(requested_image_count));
    }
    std::vector<std::string> prepared_image_paths(
            image_files.begin(),
            image_files.begin() + static_cast<std::ptrdiff_t>(prepared_image_count));

    const size_t total_requests =
            (requested_image_count > 0) ? static_cast<size_t>(requested_image_count) : prepared_image_paths.size();

    // Load optional expected labels and the class label list used for reporting.
    std::unordered_map<std::string, std::string> expected_lookup;
    if (!expected_result_path.empty() && samplesCommon::file_exists(expected_result_path)) {
        load_expected_results(expected_result_path, expected_lookup);
    } else if (!expected_result_path.empty()) {
        std::cout << style_warning("Expected result file not found; continuing without expected labels: ")
                  << expected_result_path << std::endl;
        expected_result_path.clear();
    }

    std::vector<std::string> reference_list;
    if (!labels_path.empty() && samplesCommon::file_exists(labels_path)) {
        fill_reference_list(reference_list, labels_path);
    } else if (!labels_path.empty()) {
        std::cout << style_warning("Label file not found; top-k output will use class indices only: ")
                  << labels_path << std::endl;
        labels_path.clear();
    }

    // Preprocess all unique images once on the host before worker threads start using device memory.
    ModelIO io_info;
    std::vector<InferenceItem> inference_items;
    if (!prepare_inference_items(onnx_path, image_dir, prepared_image_paths, expected_lookup, inference_items, io_info)) {
        std::cerr << "failed to prepare inference inputs" << std::endl;
        return EXIT_FAILURE;
    }
    if (inference_items.empty()) {
        std::cerr << "no prepared inference items available" << std::endl;
        return EXIT_FAILURE;
    }

    // Show the final run configuration before allocating device resources.
    print_run_configuration(
            onnx_path,
            image_dir,
            image_files.size(),
            prepared_image_paths.size(),
            total_requests,
            resolved_device_ids,
            io_info,
            check_result,
            expected_lookup.size(),
            reference_list.size(),
            output_json_path,
            "balanced round-robin");

    if (check_result && expected_lookup.empty()) {
        std::cout << style_warning("Expected-label checking requested, but no expected labels are available.")
                  << std::endl;
    }

    // Build the request plan once so every worker receives a fixed, balanced share of the workload.
    std::vector<size_t> inference_plan(total_requests);
    for (size_t index = 0; index < total_requests; ++index) {
        inference_plan[index] = index % inference_items.size();
    }
    std::vector<std::vector<size_t>> per_worker_request_indices =
            build_balanced_dispatch_plan(total_requests, static_cast<size_t>(device_count_to_use));

    std::shared_ptr<infer1::IEngine> engine_ptr = build_engine_from_onnx(onnx_path);
    if (!engine_ptr) {
        std::cerr << "failed to build engine from onnx model" << std::endl;
        return EXIT_FAILURE;
    }

    // Shared host-side state: one engine, per-device statistics, and a barrier that synchronizes worker startup.
    std::mutex context_mtx;
    std::mutex stats_mtx;
    std::mutex error_mtx;
    std::mutex sync_mtx;
    std::condition_variable sync_cv;
    size_t ready_worker_count = 0;
    bool start_processing = false;
    std::atomic<size_t> completed_requests{0};
    std::atomic<bool> worker_failed{false};
    std::vector<std::thread> workers;
    std::vector<std::string> worker_errors;

    std::vector<size_t> per_device_pictures(static_cast<size_t>(device_count_to_use), 0);
    std::vector<double> per_device_elapsed_sec(static_cast<size_t>(device_count_to_use), 0.0);
    std::vector<double> per_device_latency_sum_ms(static_cast<size_t>(device_count_to_use), 0.0);
    std::vector<InferenceReportItem> inference_results(total_requests);

    workers.reserve(static_cast<size_t>(device_count_to_use));
    std::chrono::steady_clock::time_point start_time;

    // Launch one background worker per device. Each worker owns its buffers and fixed request slice.
    for (int worker_index = 0; worker_index < device_count_to_use; ++worker_index) {
        const int rt_device = resolved_device_ids[static_cast<size_t>(worker_index)];
        workers.emplace_back([worker_index,
                              rt_device,
                              engine_ptr,
                              &context_mtx,
                              &stats_mtx,
                              &error_mtx,
                              &worker_errors,
                              &per_device_pictures,
                              &per_device_elapsed_sec,
                              &per_device_latency_sum_ms,
                              &sync_mtx,
                              &sync_cv,
                              &ready_worker_count,
                              &start_processing,
                              &inference_plan,
                              &per_worker_request_indices,
                              &inference_items,
                              &inference_results,
                              &completed_requests,
                              &worker_failed,
                              &reference_list,
                              &io_info,
                              check_result]() {
            void* input_device_ptr = nullptr;
            void* output_device_ptr = nullptr;
            void* input_host_buffer_raw = nullptr;
            void* output_host_buffer_raw = nullptr;

            // Release worker-owned buffers on every exit path.
            auto cleanup = [&]() {
                if (input_device_ptr != nullptr) {
                    rtFree(input_device_ptr);
                    input_device_ptr = nullptr;
                }
                if (output_device_ptr != nullptr) {
                    rtFree(output_device_ptr);
                    output_device_ptr = nullptr;
                }
                if (input_host_buffer_raw != nullptr) {
                    rtFreeHost(input_host_buffer_raw);
                    input_host_buffer_raw = nullptr;
                }
                if (output_host_buffer_raw != nullptr) {
                    rtFreeHost(output_host_buffer_raw);
                    output_host_buffer_raw = nullptr;
                }
            };

            size_t pictures_done = 0;
            double latency_sum_ms = 0.0;
            std::chrono::steady_clock::time_point work_start {};
            bool has_started_work = false;
            auto record_device_stats = [&]() {
                // Store this worker's completed picture count and timing for the final dashboard.
                const auto work_end = std::chrono::steady_clock::now();
                const double elapsed_sec = has_started_work
                        ? std::chrono::duration<double>(work_end - work_start).count()
                        : 0.0;
                std::lock_guard<std::mutex> stats_lock(stats_mtx);
                per_device_pictures[static_cast<size_t>(worker_index)] = pictures_done;
                per_device_elapsed_sec[static_cast<size_t>(worker_index)] = elapsed_sec;
                per_device_latency_sum_ms[static_cast<size_t>(worker_index)] = latency_sum_ms;
            };

            auto append_error = [&](const std::string& message) {
                // Propagate a worker failure to the whole run so the main thread can stop cleanly.
                worker_failed.store(true, std::memory_order_release);
                std::lock_guard<std::mutex> error_lock(error_mtx);
                worker_errors.emplace_back(message);
                sync_cv.notify_all();
            };

            // rtSetDevice: bind this worker thread to its assigned accelerator card.
            if (rtSetDevice(rt_device) != rtSuccess) {
                append_error("[" + std::to_string(worker_index) + "] failed to set device " + std::to_string(rt_device));
                cleanup();
                return;
            }
            // rtMalloc: allocate the worker's device DDR buffers for one input tensor and one output tensor.
            if (rtMalloc(&input_device_ptr, io_info.input_data_byte_size) != rtSuccess) {
                append_error("[" + std::to_string(worker_index) + "] rtMalloc failed for input buffer on device " +
                             std::to_string(rt_device));
                cleanup();
                return;
            }
            if (rtMalloc(&output_device_ptr, io_info.output_data_byte_size) != rtSuccess) {
                append_error("[" + std::to_string(worker_index) + "] rtMalloc failed for output buffer on device " +
                             std::to_string(rt_device));
                cleanup();
                return;
            }

            std::array<void*, 2> bindings {input_device_ptr, output_device_ptr};

            std::unique_ptr<infer1::IExecutionContext> context;
            {
                // createExecutionContext + warmup: serialize OpenRT context creation so kernel initialization stays stable.
                std::lock_guard<std::mutex> lock(context_mtx);
                context.reset(engine_ptr->createExecutionContext());
                if (!context) {
                    append_error("[" + std::to_string(worker_index) +
                                 "] failed to create execution context for device " +
                                 std::to_string(rt_device));
                    cleanup();
                    return;
                }
                std::string warmup_error;
                if (!execute_context_safely(*context, bindings.data(), warmup_error)) {
                    append_error("[" + std::to_string(worker_index) +
                                 "] warmup execution failed for device " +
                                 std::to_string(rt_device) + ": " + warmup_error);
                    cleanup();
                    return;
                }
            }

            // rtMallocHost: allocate page-contiguous host buffers used for host<->device copies.
            if (rtMallocHost(&input_host_buffer_raw, io_info.input_data_byte_size) != rtSuccess) {
                append_error("[" + std::to_string(worker_index) + "] rtMallocHost failed for input host buffer");
                cleanup();
                return;
            }
            if (rtMallocHost(&output_host_buffer_raw, io_info.output_data_byte_size) != rtSuccess) {
                append_error("[" + std::to_string(worker_index) + "] rtMallocHost failed for output host buffer");
                cleanup();
                return;
            }

            // Report readiness, then wait until every worker has finished context setup and warmup.
            {
                std::lock_guard<std::mutex> sync_lock(sync_mtx);
                ++ready_worker_count;
            }
            std::cout << style_dim(
                    worker_prefix(worker_index, rt_device) + " ready | assigned " +
                    std::to_string(per_worker_request_indices[static_cast<size_t>(worker_index)].size()) +
                    " req") << std::endl;
            sync_cv.notify_all();

            {
                std::unique_lock<std::mutex> sync_lock(sync_mtx);
                sync_cv.wait(sync_lock, [&]() {
                    return start_processing || worker_failed.load(std::memory_order_acquire);
                });
            }
            if (worker_failed.load(std::memory_order_acquire)) {
                record_device_stats();
                cleanup();
                return;
            }

            work_start = std::chrono::steady_clock::now();
            has_started_work = true;

            // Process only the request indices assigned to this worker by the balanced scheduler.
            for (size_t idx : per_worker_request_indices[static_cast<size_t>(worker_index)]) {
                if (worker_failed.load(std::memory_order_acquire)) {
                    break;
                }

                const InferenceItem& item = inference_items[inference_plan[idx]];
                const auto request_start = std::chrono::steady_clock::now();

                // Copy the preprocessed CHW tensor into the worker's host staging buffer.
                assertex(
                        io_info.input_data_byte_size == item.host_data.size() * sizeof(float),
                        "input data size does not match the prepared host buffer size");
                std::memcpy(input_host_buffer_raw, item.host_data.data(), io_info.input_data_byte_size);

                // rtMemcpy: transfer the prepared tensor from host memory to device DDR.
                if (rtMemcpy(
                            input_device_ptr,
                            input_host_buffer_raw,
                            io_info.input_data_byte_size,
                            rtMemcpyHostToDevice) != rtSuccess) {
                    record_device_stats();
                    append_error("[" + std::to_string(worker_index) +
                                 "] rtMemcpy failed for input data, image: " + item.relative_path);
                    cleanup();
                    return;
                }

                std::string inference_error;
                // execute_context_safely: run one inference while converting runtime failures into readable errors.
                if (!execute_context_safely(*context, bindings.data(), inference_error)) {
                    record_device_stats();
                    append_error("[" + std::to_string(worker_index) +
                                 "] inference execution failed for image: " + item.relative_path +
                                 ", device: " + std::to_string(rt_device) +
                                 ", reason: " + inference_error);
                    cleanup();
                    return;
                }

                // rtMemcpy: copy the classification scores from device DDR back to host memory.
                if (rtMemcpy(
                            output_host_buffer_raw,
                            output_device_ptr,
                            io_info.output_data_byte_size,
                            rtMemcpyDeviceToHost) != rtSuccess) {
                    record_device_stats();
                    append_error("[" + std::to_string(worker_index) +
                                 "] rtMemcpy failed for output data, image: " + item.relative_path);
                    cleanup();
                    return;
                }

                const auto request_end = std::chrono::steady_clock::now();
                const double request_latency_ms =
                        std::chrono::duration<double, std::milli>(request_end - request_start).count();
                latency_sum_ms += request_latency_ms;

                // Decode the top-k prediction list that will be written to logs and the JSON report.
                float* output_data = static_cast<float*>(output_host_buffer_raw);
                auto top_k = get_top_k(output_data, io_info.output_class_count, 5);

                auto& report_item = inference_results[idx];
                report_item.request_index = idx;
                report_item.worker_index = worker_index;
                report_item.device_id = rt_device;
                report_item.image_relative_path = item.relative_path;
                report_item.expected_label = item.expected_label;
                report_item.has_expected_label = !item.expected_label.empty();
                report_item.latency_ms = request_latency_ms;
                report_item.top_predictions.clear();
                report_item.top_predictions.reserve(top_k.size());

                for (size_t rank = 0; rank < top_k.size(); ++rank) {
                    TopPrediction prediction;
                    prediction.rank = static_cast<int>(rank + 1);
                    prediction.class_index = top_k[rank].second;
                    prediction.score = top_k[rank].first;
                    prediction.label = label_for_class(reference_list, prediction.class_index);
                    report_item.top_predictions.emplace_back(std::move(prediction));
                }

                // Compare the prediction list with the expected label when the CSV file provides one.
                if (report_item.has_expected_label) {
                    if (!report_item.top_predictions.empty()) {
                        report_item.top1_match = label_matches_expected(
                                report_item.expected_label,
                                report_item.top_predictions.front().label);
                    }
                    for (const auto& prediction : report_item.top_predictions) {
                        if (label_matches_expected(report_item.expected_label, prediction.label)) {
                            report_item.top5_match = true;
                            break;
                        }
                    }

                    if (check_result && !report_item.top5_match) {
                        std::cerr << "[" << worker_index << "] Verification failed for image: "
                                  << item.relative_path << ", expected: " << report_item.expected_label
                                  << ", actual labels: ";
                        for (size_t t = 0; t < report_item.top_predictions.size(); ++t) {
                            std::cerr << report_item.top_predictions[t].label;
                            if (t + 1 < report_item.top_predictions.size()) {
                                std::cerr << ", ";
                            }
                        }
                        std::cerr << std::endl;
                    }
                }

                ++pictures_done;
                completed_requests.fetch_add(1, std::memory_order_relaxed);
            }

            record_device_stats();
            cleanup();
            std::cout << style_dim(worker_prefix(worker_index, rt_device) + " complete") << std::endl;
        });
    }

    // Wait until all workers are ready, then release the barrier so all devices start processing together.
    {
        std::unique_lock<std::mutex> sync_lock(sync_mtx);
        sync_cv.wait(sync_lock, [&]() {
            return ready_worker_count == static_cast<size_t>(device_count_to_use) ||
                   worker_failed.load(std::memory_order_acquire);
        });
        start_time = std::chrono::steady_clock::now();
        start_processing = true;
    }
    sync_cv.notify_all();

    // Join every worker before summarizing the results.
    for (auto& worker : workers) {
        worker.join();
    }

    if (worker_failed.load(std::memory_order_acquire) || completed_requests.load() != total_requests) {
        for (const auto& error : worker_errors) {
            std::cerr << style_error(error) << std::endl;
        }
        std::cerr << style_error("Inference did not finish successfully.") << std::endl;
        return EXIT_FAILURE;
    }

    // Compute the aggregate runtime and per-device performance summary for the final dashboard.
    const auto end_time = std::chrono::steady_clock::now();
    const double all_devices_elapsed_sec =
            std::chrono::duration<double>(end_time - start_time).count();
    const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();

    size_t total_pictures = 0;
    std::vector<DevicePerformance> device_performance;
    device_performance.reserve(static_cast<size_t>(device_count_to_use));
    for (int d = 0; d < device_count_to_use; ++d) {
        const size_t n = per_device_pictures[static_cast<size_t>(d)];
        const double elapsed_sec = per_device_elapsed_sec[static_cast<size_t>(d)];
        const double latency_sum_ms = per_device_latency_sum_ms[static_cast<size_t>(d)];
        total_pictures += n;

        DevicePerformance stats;
        stats.worker_index = d;
        stats.device_id = resolved_device_ids[static_cast<size_t>(d)];
        stats.pictures = n;
        stats.elapsed_sec = elapsed_sec;
        stats.throughput_pps = (elapsed_sec > 0.0) ? (static_cast<double>(n) / elapsed_sec) : 0.0;
        stats.average_latency_ms = (n > 0) ? (latency_sum_ms / static_cast<double>(n)) : 0.0;
        device_performance.emplace_back(stats);
    }

    const double aggregate_pps =
            (all_devices_elapsed_sec > 0.0)
                    ? (static_cast<double>(total_pictures) / all_devices_elapsed_sec)
                    : 0.0;

    // Reduce the per-request report list into top-1/top-5 accuracy metrics when expected labels exist.
    size_t expected_label_count = 0;
    size_t top1_hits = 0;
    size_t top5_hits = 0;
    double total_latency_ms = 0.0;
    for (const auto& result : inference_results) {
        total_latency_ms += result.latency_ms;
        if (!result.has_expected_label) {
            continue;
        }
        ++expected_label_count;
        if (result.top1_match) {
            ++top1_hits;
        }
        if (result.top5_match) {
            ++top5_hits;
        }
    }
    const double average_latency_ms =
            (total_pictures > 0) ? (total_latency_ms / static_cast<double>(total_pictures)) : 0.0;

    // Print the aggregate dashboard, then persist the same information into the JSON report.
    print_performance_dashboard(
            elapsed_ms,
            all_devices_elapsed_sec,
            total_pictures,
            static_cast<size_t>(device_count_to_use),
            aggregate_pps,
            average_latency_ms,
            device_performance,
            expected_label_count,
            top1_hits,
            top5_hits);

    if (!write_json_report(
                output_json_path,
                onnx_path,
                image_dir,
                labels_path,
                expected_result_path,
                io_info,
                resolved_device_ids,
                device_performance,
                prepared_image_paths.size(),
                total_requests,
                elapsed_ms,
                all_devices_elapsed_sec,
                aggregate_pps,
                average_latency_ms,
                expected_label_count,
                top1_hits,
                top5_hits,
                inference_results)) {
        std::cerr << style_error("Failed to write json report: ") << output_json_path << std::endl;
        return EXIT_FAILURE;
    }

    std::cout << style_success("JSON report saved -> ") << output_json_path << std::endl;
    return 0;
}
