// Copyright 2022 Google LLC
//
// Licensed under the Apache License, Version 2.0

#include "libs/base/filesystem.h"
#include "libs/base/led.h"
#include "libs/base/strings.h"
#include "libs/base/tasks.h"
#include "libs/base/timer.h"
#include "libs/tpu/edgetpu_manager.h"

#include "libs/tensorflow/utils.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/recording_micro_interpreter.h"
#include "third_party/tflite-micro/tensorflow/lite/schema/schema_generated.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/all_ops_resolver.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"

#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"
// #include "person_detect.h"
// #include "mcu.h"

#include <cstdio>
#include <vector>
#include <cstring>
#include <cstdint>

// Runs face detection on the Edge TPU, using the on-board camera, printing
// results to the serial console and turning on the User LED when a face
// is detected.
//
// 1) Change model, resolver to load, 
// 2) Change CMakeLists.txt model to load

namespace coralmicro {
namespace {


// 이 줄을 추가하여 태스크 우선순위를 정의합니다.
constexpr int kAppTaskPriority = tskIDLE_PRIORITY + 1;

constexpr int kPersonIndex = 1;
constexpr int kNotAPersonIndex = 0;
constexpr int kTensorArenaSize1 = 2 * 1024 * 1024;
// constexpr int kTensorArenaSize2 = 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena1, kTensorArenaSize1);
// STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena2, kTensorArenaSize2);

constexpr char kModelPath[] =
    // "/models/mcu/efficientnet-edgetpu-S_quant.tflite";
    // "/models/mcu/efficientnet-edgetpu-S_quant.tflite";
    // "/models/mobilenet_v1_1.0_224_quant.tflite";
    "/models/mobilenet_v2_1.0_224_quant.tflite";
    // "/models/person_detect_model.tflite";
    // "/models/mcunet-320kb-1mb_imagenet.tflite";

constexpr char kInputRawPath[] = "/models/banana_int8_224_1.raw";

// constexpr char kModelPath2[] =
    // "/models/mcunet-320kb-1mb_imagenet.tflite";
    // "/models/trained_lstm_int8.tflite";

[[noreturn]] void TASK1(void* param) {
  vTaskDelay(pdMS_TO_TICKS(1000));

  /////////// Load Model ///////////
  std::vector<uint8_t> model;

  const int num_inferences = 1;
  const int BANANA_INDEX = 955; // ImageNet에서 바나나의 실제 인덱스는 954입니다.
  std::vector<int> accuracy_table;
  std::vector<uint64_t> times_ms;
  accuracy_table.reserve(num_inferences);
  times_ms.reserve(num_inferences);

  if (!LfsReadFile(kModelPath, &model)) {
    printf("TASK1: Failed to read model: %s\r\n", kModelPath);
    vTaskSuspend(nullptr);
  }

  printf("TASK1: Model load done\r\n");
  fflush(stdout);
  //////////////////////////////////

  /////////// Interprete ///////////
  tflite::MicroErrorReporter error_reporter;
  
  // efficientnet-edgetpu-S_quant
  // tflite::MicroMutableOpResolver<7> resolver;
  // resolver.AddConv2D();
  // resolver.AddDepthwiseConv2D();
  // resolver.AddSoftmax();
  // resolver.AddMean();
  // resolver.AddQuantize();
  // resolver.AddAdd();
  // resolver.AddFullyConnected();

  // mobilenet_v1_1.0_224_quant
  tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddQuantize();
  resolver.AddAveragePool2D();
  resolver.AddReshape();
  resolver.AddSoftmax();

  printf("TASK1: Resolver done\r\n");
  fflush(stdout);

  /*
  // person_detect
  tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddAveragePool2D();
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddSoftmax();
  
  // mcunet
  tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddConv2D();
  resolver.AddPad();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddAdd();
  resolver.AddAveragePool2D();
  */

  const tflite::Model* model_data = tflite::GetModel(model.data());
  if (model_data->version() != TFLITE_SCHEMA_VERSION) {
      printf("Model schema version %lu is not equal to supported version %d.\r\n",
              model_data->version(), TFLITE_SCHEMA_VERSION);
      vTaskSuspend(nullptr);
  }

  tflite::RecordingMicroInterpreter interpreter(model_data, resolver,
                                        tensor_arena1, kTensorArenaSize1, &error_reporter);
  
  // tflite::MicroInterpreter interpreter(tflite::GetModel(person_detect_model_tflite), resolver,
  //                                       tensor_arena1, kTensorArenaSize1, &error_reporter);
  //////////////////////////////////

  //////// AllocateTensor /////////
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("TASK1: AllocateTensors() failed\r\n");
    vTaskSuspend(nullptr);
  }

  printf("TASK1: Allocation done\r\n");
  fflush(stdout);
  auto* input = interpreter.input_tensor(0);
  // printf("Input: type=%d, scale=%f, zero_point=%d, dims=%d %d %d %d",
  //   input->type, input->params.scale, input->params.zero_point,
  //   input->dims->data[0], input->dims->data[1],
  //   input->dims->data[2], input->dims->data[3]);

  // TfLiteTensor* o = interpreter.output(0);
  // printf("Output: type=%d, scale=%f, zero_point=%d, dims=%d %d",
  //             o->type, o->params.scale, o->params.zero_point,
  //             o->dims->data[0], o->dims->data[1]);


  if (!LfsReadFile(kInputRawPath, tflite::GetTensorData<uint8_t>(input),
                    input->bytes)) {
    printf("TASK1: Failed to load input image\r\n");
    vTaskSuspend(nullptr);
  }
  //////////////////////////////////
  printf("TASK1: Input done\r\n");
  fflush(stdout);

  size_t used_bytes = interpreter.arena_used_bytes();
  printf("Tensor Arena Usage: %u bytes (%.2f KB, %.2f MB)\r\n", 
          used_bytes, static_cast<float>(used_bytes) / 1024.0f, static_cast<float>(used_bytes) / (1024.0f *1024.0f));
  fflush(stdout);

  /////////// Inference ////////////
  printf("TASK1: Inference starts\r\n");
  fflush(stdout);
  // while (true) {
  for(int i=0; i<num_inferences; i++) {
    printf("========================================\n");
    uint64_t start = TimerMillis();
    if (interpreter.Invoke() != kTfLiteOk) {
      printf("TASK1: Inference failed\r\n");
    } else {
      interpreter.GetMicroAllocator().PrintAllocations();
      // auto* output = interpreter.output(0);
      auto* output = interpreter.output(0);
      int8_t* output_data = output->data.int8;
      // 출력 텐서의 크기 (클래스 개수, ImageNet의 경우 1000)
      const int output_size = output->bytes;

      // 3. 가장 높은 점수를 가진 클래스 찾기
      int top_class_index = 0;
      int8_t max_score = -128;
      for (int j = 0; j < output->bytes; ++j) {
        if (output_data[j] > max_score) {
          max_score = output_data[j];
          top_class_index = j;
        }
      }
      accuracy_table.push_back(top_class_index);

      // 4. 최종 결과 출력
      uint64_t latency_ms = (TimerMillis() - start);
      times_ms.push_back(latency_ms);

      /*
      ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
      auto* output = interpreter.output(0);
      Person detection output validation code
      Extracting output result about person detect.
      Process the inference results.
      auto person_score =
      static_cast<int8_t>(output->data.uint8[kPersonIndex]);
      auto no_person_score =
      static_cast<int8_t>(output->data.uint8[kNotAPersonIndex]);
      
      time.push_back((static_cast<float>(TimerMicros()) - start)/1000);
      printf("Task 1 %dth latency: %.6f ms (score: %d)\r\n", n+1, (static_cast<float>(TimerMicros()) - start)/1000, person_score);
      printf("Task 1 %dth latency: %.6f ms\r\n", n+1, (static_cast<float>(TimerMicros()) - start)/1000);
      ///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
      */
      fflush(stdout);
    }
    taskYIELD();
    // vTaskDelay(pdMS_TO_TICKS(1));
  }
  printf("\n=========== Inference Completed ===========\r\n");
  int correct_predictions = 0;
  int i = 0;
  for (int result_index : accuracy_table) {
      printf("%d's result_index: %d\n", i++, result_index);
      if (result_index == BANANA_INDEX) {
          correct_predictions++;
      }
  }

  float accuracy_percent = (static_cast<float>(correct_predictions) / num_inferences) * 100.0f;
  printf("Accuracy for 'banana' (Index %d):\r\n", BANANA_INDEX);
  printf("Correct: %d / %d (%.2f%%)\r\n", correct_predictions, num_inferences, accuracy_percent);

  float sum = 0.f; for (uint64_t t : times_ms) sum += static_cast<float>(t);
  float avg = times_ms.empty() ? 0.f : sum / times_ms.size();
  float avg_thr = (avg > 0.f) ? 1.f / avg : 0.f;
  printf("=== Task 1 Performance Summary (MCU/MOBILENET) ===\r\n");
  printf("Average Latency   : %.3f s\r\n", avg/1000.0f);
  printf("Average Throughput: %.2f inferences/sec\r\n", avg_thr*1000.0f);
  printf("============================================\r\n");
  fflush(stdout);

  vTaskDelete(NULL);
  //////////////////////////////////
}

/*
[[noreturn]] void TASK2(void* param) {
  vTaskDelay(pdMS_TO_TICKS(1000));

  /////////// Load Model ////////////
  std::vector<uint8_t> model;
  if (!LfsReadFile(kModelPath2, &model)) {
    printf("TASK2: Failed to read model: %s\r\n", kModelPath2);
    vTaskSuspend(nullptr);
  }
  printf("TASK2: Model load done\r\n");
  fflush(stdout);
  //////////////////////////////////

  //////////// Interprete //////////
  tflite::MicroErrorReporter error_reporter;
  
  // LSTM
  // tflite::MicroMutableOpResolver<4> resolver;
  // resolver.AddUnidirectionalSequenceLSTM();
  // resolver.AddReshape();
  // resolver.AddFullyConnected();
  // resolver.AddSoftmax();

  // mcunet
  tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddConv2D();
  resolver.AddPad();
  resolver.AddDepthwiseConv2D();
  resolver.AddReshape();
  resolver.AddAdd();
  resolver.AddAveragePool2D();
 
  tflite::MicroInterpreter interpreter(tflite::GetModel(model.data()), resolver,
                                       tensor_arena2, kTensorArenaSize2, &error_reporter);

  // tflite::MicroInterpreter interpreter(tflite::GetModel(mcunet_320kb_1mb_imagenet_tflite), resolver,
  //                                      tensor_arena2, kTensorArenaSize2, &error_reporter);

  //////////////////////////////////

  ///////// AllocateTensor /////////
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    printf("TASK2: AllocateTensors() failed\r\n");
        vTaskSuspend(nullptr);
  }
  
  TfLiteTensor* input = interpreter.input(0);

  // Input setting for LSTM
  // std::vector<uint8_t> input_data(input->bytes, 0x1);  // 예시로 중간값(64)으로 채움
  // memcpy(input->data.uint8, input_data.data(), input->bytes);

  // Input setting for MCUNET
  if (!LfsReadFile("/models/apple_float32.raw", tflite::GetTensorData<uint8_t>(input),
                    input->bytes)) {
    printf("TASK2: Failed to load input image\r\n");
    vTaskSuspend(nullptr);
  }
  //////////////////////////////////

  //////////// Inference ///////////
  std::vector<float> time;
  int n = 0;
  // while (true) {
  while (n < 30) {
    float start = static_cast<float>(TimerMicros());
    if (interpreter.Invoke() != kTfLiteOk) {
      printf("TASK2: Inference failed\r\n");
    } else {
      // time.push_back((static_cast<float>(TimerMicros()) - start)/1000);
      printf("Task 2 %dth latency: %.6f ms\r\n", n+1, (static_cast<float>(TimerMicros()) - start)/1000);
      // fflush(stdout);
      // TfLiteTensor* output = interpreter.output(0);

      // printf("%d's [latency, result]: [%.6fms, %d]\r\n", n++, elapsed_ms, output->data.uint8[0]);
      // int8_t* output_data = output->data.int8;
      // int output_size = output->bytes; // 보통 1000 바이트, 즉 1000개 클래스

      // 예) 가장 높은 점수(최댓값) 찾기
      // int max_index = 0;
      // int8_t max_value = output_data[0];
      // for (int i = 1; i < output_size; i++) {
      //     if (output_data[i] > max_value) {
      //         max_value = output_data[i];
      //         max_index = i;
      //     }
      // }
    }
    // vTaskDelay(pdMS_TO_TICKS(1));
    taskYIELD();
    n++;
  }
  // for(unsigned int i=0; i < time.size(); i++){
  //   printf("Task 2 %dth latency: %.6f ms\r\n", i+1, time[i]);
  //   fflush(stdout);
  // }
  vTaskDelete(NULL);
  ////////////////////////////////////
}
*/

[[noreturn]] void Main() {
  // Task 시작 부분
  LedSet(Led::kUser, 1);  // User LED ON

  xTaskCreate(TASK1, "task1", configMINIMAL_STACK_SIZE * 30, nullptr, kAppTaskPriority, nullptr);
  // xTaskCreate(TASK2, "task2", configMINIMAL_STACK_SIZE * 30, nullptr, kAppTaskPriority, nullptr);
  vTaskSuspend(NULL);
}

}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  coralmicro::Main();
}
