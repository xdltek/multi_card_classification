cmake_minimum_required(VERSION 3.10)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -std=c++17 -O0 -Wno-write-strings -Wno-error=deprecated-declarations -Wno-deprecated-declarations -Werror")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,-rpath -Wl,$ORIGIN")

ADD_DEFINITIONS("-DENABLE_PERFETTO_TRACE")

set(SAMPLE_NAME multi_card_demo)
project(${SAMPLE_NAME} VERSION 1.0)

set(SAMPLE_SOURCE_FILES
        main.cpp
        ../common/infer/infer_sample_base.cpp
        ../common/calibrator/calibrator.cpp
        ../common/parser_param.cpp
        ../common/logger.cpp
)

include_directories(
        ../common/infer
        ../common/calibrator
        ../common
)

include(../CMakeTemplateAll.txt)

configure_file("reference_labels.txt" "reference_labels.txt" COPYONLY)
configure_file("expected_result.txt" "expected_result.txt" COPYONLY)
file(GLOB IMAGE_FOR_TESTING_FILES "../doc/images/*")
file(COPY ${IMAGE_FOR_TESTING_FILES} DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/images")
