# Multi Card Classification
![XDL Logo](doc/logo/logo_color_horizontal.png)

## Overview

`multi_card_classification` is a host-side C++ demo for running image classification across multiple RPP accelerator cards at the same time.

The demo:

- loads one ONNX classification model,
- preprocesses images on the host,
- distributes inference requests evenly across multiple devices,
- collects top-1 to top-5 predictions,
- prints a performance dashboard,
- writes a structured JSON report to disk.

The main implementation is in [multi_card_demo/main.cpp](./multi_card_demo/main.cpp). The source file keeps comments short; this README holds the longer runtime and workflow explanation.

## Hardware And Runtime Notes

This demo uses **RPP accelerator cards**, not NVIDIA GPUs.

Important runtime concepts used by the code:

- **Host memory**: CPU memory used for image preprocessing and JSON generation.
- **Device DDR**: card global memory allocated by `rtMalloc` and released by `rtFree`.
- **Pinned host buffers**: page-contiguous host buffers allocated by `rtMallocHost` and released by `rtFreeHost`.

Important runtime APIs used in the workflow:

- `rtGetDeviceCount`: query how many accelerator cards are available.
- `rtSetDevice`: bind one worker thread to one device.
- `rtMalloc` / `rtFree`: allocate and free device DDR buffers.
- `rtMallocHost` / `rtFreeHost`: allocate and free host staging buffers.
- `rtMemcpy`: move tensor data between host memory and device DDR.
- `createExecutionContext`: create one OpenRT execution context for one worker.
- `execute`: run one inference request with the current input/output bindings.

## Before You Run

The driver and RPP service must be started before running the demo.

### 1. Install The Driver

```bash
cd $HOME/azurengine/rpp_drv
sudo insmod rpp.ko
sudo chmod 666 /dev/rpp*_entire_ctrl
```

### 2. Start The RPP Service

```bash
cd /usr/local/rpp/bin/
./rpp_server
```

Keep `rpp_server` running while you execute the demo.

## Workflow

### High-Level Flow

1. Parse CLI arguments and resolve the model path, image directory, device list, and JSON output path.
2. Discover images and preprocess each unique image on the host into CHW float tensors.
3. Load optional expected labels and reference labels for top-k decoding.
4. Build one OpenRT engine from the ONNX model.
5. Create one worker thread per device.
6. For each worker:
   - bind the thread to one device with `rtSetDevice`,
   - allocate device DDR buffers,
   - create and warm up one execution context,
   - allocate pinned host buffers,
   - wait at the startup barrier.
7. Release the barrier after all workers are ready.
8. Run balanced multi-card inference:
   - copy one prepared tensor from host memory to device DDR,
   - execute inference,
   - copy classification scores back to host memory,
   - decode top-1 to top-5 predictions,
   - update per-device and aggregate statistics.
9. Print the final performance dashboard.
10. Write the JSON report with workload, performance, accuracy, and per-request predictions.

### Workflow Diagram

```text
+---------------------------+
| main(argc, argv)          |
+-------------+-------------+
              |
              v
+---------------------------+
| Parse CLI arguments       |
| Resolve model / images    |
| Resolve devices           |
+-------------+-------------+
              |
              v
+---------------------------+
| prepare_inference_items   |
| - inspect ONNX I/O shape  |
| - preprocess host images  |
| - pack CHW tensors        |
+-------------+-------------+
              |
              v
+---------------------------+
| build_engine_from_onnx    |
| - parse ONNX              |
| - build shared engine     |
+-------------+-------------+
              |
              v
+---------------------------+
| Spawn one worker/device   |
+-------------+-------------+
              |
              v
  +-----------------------------+
  | worker thread               |
  | - rtSetDevice               |
  | - rtMalloc / rtMallocHost   |
  | - createExecutionContext    |
  | - warmup execute            |
  | - wait at barrier           |
  +-------------+---------------+
                |
                v
  +-----------------------------+
  | balanced request loop       |
  | - rtMemcpy H2D              |
  | - execute                   |
  | - rtMemcpy D2H              |
  | - top-k decode              |
  | - stats update              |
  +-------------+---------------+
                |
                v
+---------------------------+
| print_performance_dashboard|
+-------------+-------------+
              |
              v
+---------------------------+
| write_json_report         |
| -> inference_result.json  |
+---------------------------+
```

## Summary Table

| Phase | Function | Purpose |
| --- | --- | --- |
| Input preparation | `prepare_inference_items` | Inspect the model shape, preprocess images, and build reusable host tensors. |
| Engine build | `build_engine_from_onnx` | Build one shared OpenRT engine from the ONNX model. |
| Scheduling | `build_balanced_dispatch_plan` | Distribute inference requests evenly across all active workers. |
| Worker execution | worker lambda in `main` | Allocate buffers, warm up the context, run inference, and collect results. |
| Reporting | `print_performance_dashboard` | Show aggregate and per-device performance in the terminal. |
| Persistence | `write_json_report` | Save model/workload/performance/result data into JSON. |

## Build

From the module root:

```bash
cd multi_card_classification
cmake ..
make -j
```

## Run

### Default Example

```bash
cd multi_card_classification/build/multi_card_demo/
./multi_card_demo --onnx "your resnet50.onnx file" -d 0 -n 10000
```

### Example With Explicit Output JSON

```bash
cd multi_card_classification/build/multi_card_demo/
./multi_card_demo \
  --onnx resnet50.onnx \
  --image-dir images \
  --device-count 12 \
  --image-count 10000 \
  --output-json inference_result.json
```

## Runtime Inputs And Outputs

Copied runtime assets used by the sample target:

- `multi_card_demo/reference_labels.txt`: label list used to decode classification indices.
- `multi_card_demo/expected_result.txt`: optional expected labels used for result checking.
- `doc/images/*`: source test images copied into the build tree as `images/`.

Runtime outputs:

- terminal performance dashboard,
- `inference_result.json` (or the path provided with `--output-json`).

## Notes

- The balanced scheduler distributes requests evenly across all active devices.
- The worker startup barrier ensures all devices finish context setup before inference begins.
- Context warmup is serialized to avoid OpenRT kernel initialization races during startup.
