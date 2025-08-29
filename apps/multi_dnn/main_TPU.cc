// Copyright 2022 Google LLC
//
// Licensed under the Apache License, Version 2.0

#include "libs/base/filesystem.h"
#include "libs/base/led.h"
#include "libs/base/tasks.h"
#include "libs/base/timer.h"

#include "libs/tpu/edgetpu_manager.h"
#include "libs/tensorflow/posenet.h"  // Posenet custom decoder op
#include "libs/tensorflow/utils.h"

#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "third_party/tflite-micro/tensorflow/lite/schema/schema_generated.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/kernels/micro_ops.h"

#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace coralmicro {
namespace {

// weight를 SRAM에 load. TPU에서 arena size를 크게 잡음
constexpr int kTensorArenaSize1 = 2 * 1024 * 1024;
constexpr int kTensorArenaSize2 = 2 * 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena1, kTensorArenaSize1);
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena2, kTensorArenaSize2);
// STATIC_TENSOR_ARENA_IN_OCRAM(tensor_arena1, kTensorArenaSize1);
// STATIC_TENSOR_ARENA_IN_OCRAM(tensor_arena2, kTensorArenaSize2);

// Edge TPU-compiled posenet model + test input
constexpr char kModelPath1[]   = "/models/posenet_mobilenet_v1_075_324_324_16_quant_decoder_edgetpu.tflite";
constexpr char kInputRawPath1[] = "/models/posenet_test_input_324.bin";

// Edge TPU-compiled classifier + test input
// constexpr char kModelPath2[]   = "/models/mobilenet_v1_1.0_224_quant_edgetpu.tflite";
constexpr char kModelPath2[]   = "/models/mobilenet_v2_quantized_1x3x224x224_edgetpu.tflite";
constexpr char kInputRawPath2[] = "/models/apple.raw";

/////////// TASK 1: Posenet ///////////
[[noreturn]] void TASK1(void* param) {
  vTaskDelay(pdMS_TO_TICKS(1000));

  // 1) Open Edge TPU
  auto tpu_ctx = EdgeTpuManager::GetSingleton()->OpenDevice(PerformanceMode::kMax);
  if (!tpu_ctx) {
    printf("TASK1: Failed to open Edge TPU device\r\n");
    vTaskSuspend(nullptr);
  }

  // 2) Load model
  std::vector<uint8_t> model_buf;
  if (!LfsReadFile(kModelPath1, &model_buf)) {
    printf("TASK1: Failed to read model: %s\r\n", kModelPath1);
    vTaskSuspend(nullptr);
  }
  const tflite::Model* model = tflite::GetModel(model_buf.data());
  // if (model->version() != TFLITE_SCHEMA_VERSION) {
  //   printf("TASK1: Model schema mismatch (%lu != %d)\r\n",
  //          model->version(), TFLITE_SCHEMA_VERSION);
  //   vTaskSuspend(nullptr);
  // }
  flatbuffers::Verifier v(model_buf.data(), model_buf.size());
  if (!tflite::VerifyModelBuffer(v)) {
    printf("TASK1: VerifyModelBuffer FAILED (not a valid TFLite flatbuffer)\r\n");
  }
  printf("TASK1: model->version() = %lu, expected = %d\r\n",
        model->version(), TFLITE_SCHEMA_VERSION);
        


  // 3) Resolver & Interpreter
  tflite::MicroErrorReporter error_reporter;
  tflite::MicroMutableOpResolver<2> resolver;
  resolver.AddCustom(kCustomOp, RegisterCustomOp());                 // Edge TPU op
  resolver.AddCustom(kPosenetDecoderOp, RegisterPosenetDecoderOp()); // Posenet decoder

  tflite::MicroInterpreter interpreter(model, resolver,
                                       tensor_arena1, kTensorArenaSize1,
                                       &error_reporter);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("TASK1: AllocateTensors() failed\r\n");
    vTaskSuspend(nullptr);
  }

  // 4) Load input
  TfLiteTensor* input = interpreter.input(0);
  if (!LfsReadFile(kInputRawPath1, tflite::GetTensorData<uint8_t>(input), input->bytes)) {
    printf("TASK1: Failed to load input: %s\r\n", kInputRawPath1);
    vTaskSuspend(nullptr);
  }

  // 5) Inference loop + PERF
  std::vector<float> times_ms;
  for (int n = 0; n < 30; ++n) {
    float t0 = static_cast<float>(TimerMicros());
    if (interpreter.Invoke() != kTfLiteOk) {
      printf("TASK1: Inference failed at %d\r\n", n + 1);
    } else {
      float t1 = static_cast<float>(TimerMicros());
      float lat = (t1 - t0) / 1000.0f;
      times_ms.push_back(lat);
      float thr = 1000.0f / lat;
      printf("Task 1 %2dth latency: %.3f ms, throughput: %.2f inferences/sec\r\n",
             n + 1, lat, thr);
    }
    taskYIELD();
  }

  // 6) Summary
  float sum = 0.f; for (float t : times_ms) sum += t;
  float avg = times_ms.empty() ? 0.f : sum / times_ms.size();
  float avg_thr = (avg > 0.f) ? 1000.f / avg : 0.f;
  printf("=== Task 1 Performance Summary (TPU/Posenet) ===\r\n");
  printf("Average Latency   : %.3f ms\r\n", avg);
  printf("Average Throughput: %.2f inferences/sec\r\n", avg_thr);

  vTaskDelete(nullptr);

}

/////////// TASK 2: Classifier ///////////
[[noreturn]] void TASK2(void* param) {
  vTaskDelay(pdMS_TO_TICKS(1000));

  // 1) Open Edge TPU
  auto tpu_ctx = EdgeTpuManager::GetSingleton()->OpenDevice(PerformanceMode::kMax);
  if (!tpu_ctx) {
    printf("TASK2: Failed to open Edge TPU device\r\n");
    vTaskSuspend(nullptr);
  }

  // 2) Load model
  std::vector<uint8_t> model_buf;
  if (!LfsReadFile(kModelPath2, &model_buf)) {
    printf("TASK2: Failed to read model: %s\r\n", kModelPath2);
    vTaskSuspend(nullptr);
  }
  const tflite::Model* model = tflite::GetModel(model_buf.data());
  // if (model->version() != TFLITE_SCHEMA_VERSION) {
  //   printf("TASK2: Model schema mismatch (%lu != %d)\r\n",
  //          model->version(), TFLITE_SCHEMA_VERSION);
  //   vTaskSuspend(nullptr);
  // }
  flatbuffers::Verifier v(model_buf.data(), model_buf.size());
  if (!tflite::VerifyModelBuffer(v)) {
    printf("TASK2: VerifyModelBuffer FAILED (not a valid TFLite flatbuffer)\r\n");
  }
  printf("TASK2: model->version() = %lu, expected = %d\r\n",
        model->version(), TFLITE_SCHEMA_VERSION);

  // 3) Resolver & Interpreter
  tflite::MicroErrorReporter error_reporter;
  tflite::MicroMutableOpResolver<2> resolver;
  resolver.AddCustom(kCustomOp, RegisterCustomOp());  // Edge TPU op only
  resolver.AddTranspose();                         

  tflite::MicroInterpreter interpreter(model, resolver,
                                      tensor_arena2, kTensorArenaSize2,
                                      &error_reporter);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("TASK2: AllocateTensors() failed\r\n");
    vTaskSuspend(nullptr);
  }

  // 4) Load input
  TfLiteTensor* input = interpreter.input(0);
  if (!LfsReadFile(kInputRawPath2, tflite::GetTensorData<uint8_t>(input), input->bytes)) {
    printf("TASK2: Failed to load input: %s (expect %d bytes)\r\n",
           kInputRawPath2, input->bytes);
    vTaskSuspend(nullptr);
  }

  // 5) Inference loop + PERF
  std::vector<float> times_ms;
  for (int n = 0; n < 30; ++n) {
    float t0 = static_cast<float>(TimerMicros());
    if (interpreter.Invoke() != kTfLiteOk) {
      printf("TASK2: Inference failed at %d\r\n", n + 1);
    } else {
      float t1 = static_cast<float>(TimerMicros());
      float lat = (t1 - t0) / 1000.0f;
      times_ms.push_back(lat);
      float thr = 1000.0f / lat;
      printf("Task 2 %2dth latency: %.3f ms, throughput: %.2f inferences/sec\r\n",
             n + 1, lat, thr); 
    }
    taskYIELD();
  }

  // 6) Summary
  
  float sum = 0.f; for (float t : times_ms) sum += t;
  float avg = times_ms.empty() ? 0.f : sum / times_ms.size();
  float avg_thr = (avg > 0.f) ? 1000.f / avg : 0.f;
  printf("=== Task 2 Performance Summary (TPU/Classifier) ===\r\n");
  printf("Average Latency  : %.3f ms\r\n", avg);
  printf("Average Throughput: %.2f inferences/sec\r\n", avg_thr);

  vTaskDelete(nullptr);
  
}

/////////// mian //////////////
[[noreturn]] void Main() {
  LedSet(Led::kUser, true);

  // xTaskCreate(TASK1, "task1_tpu", configMINIMAL_STACK_SIZE * 30, nullptr, kAppTaskPriority, nullptr);
  xTaskCreate(TASK2, "task2_tpu", configMINIMAL_STACK_SIZE * 30, nullptr, kAppTaskPriority, nullptr);

  vTaskSuspend(nullptr); 
  vTaskSuspend(nullptr); 
}

}  // namespace 
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
}
