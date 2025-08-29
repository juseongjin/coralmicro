// Copyright 2022 Google LLC
//
// Licensed under the Apache License, Version 2.0

#include "libs/base/filesystem.h"
#include "libs/base/led.h"
#include "libs/base/strings.h"
#include "libs/base/tasks.h"
#include "libs/base/timer.h"
#include "libs/tpu/edgetpu_manager.h"
#include "libs/tensorflow/posenet.h"  // Posenet custom decoder op

#include "libs/tensorflow/utils.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_interpreter.h"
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
constexpr int kTensorArenaSize1 = 3 * 1024 * 1024;
// constexpr int kTensorArenaSize2 = 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena1, kTensorArenaSize1);
// STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena2, kTensorArenaSize2);

constexpr char kModelPath[] =
    "/models/mobilenet_v1_1.0_224_quant_edgetpu.tflite"; // new
    // "/models/mobilenet_v1_1.0_224_quant_edgetpu2.tflite"; // original
    // "/models/tpu/efficient/efficientnet-edgetpu-S_quant_edgetpu.tflite";
    // "/models/tpu/efficientnet-edgetpu-S_quant_edgetpu.tflite";
    // "/models/posenet_mobilenet_v1_075_324_324_16_quant_decoder_edgetpu.tflite";

constexpr char kInputRawPath[] = "/models/banana_int8_224_1.raw";
// constexpr char kModelPath2[] =
    // "/models/mcunet-320kb-1mb_imagenet.tflite";
    // "/models/trained_lstm_int8.tflite";

[[noreturn]] void TASK1(void* param) {
    const int num_inferences = 5;
    const int BANANA_INDEX = 955;
    std::vector<int> accuracy_table;
    std::vector<uint64_t> times_ms;
    accuracy_table.reserve(num_inferences);
    times_ms.reserve(num_inferences);

    vTaskDelay(pdMS_TO_TICKS(1000));

    // Edge tpu context 
    auto tpu_context =
        EdgeTpuManager::GetSingleton()->OpenDevice(PerformanceMode::kMax);
    if (!tpu_context) {
        printf("Failed to get tpu context.\r\n");
        vTaskSuspend(nullptr);
    }

    /////////// Load Model ///////////
    std::vector<uint8_t> model; // store for flatbuffer model
    if (!LfsReadFile(kModelPath, &model)) {
        printf("TASK1: Failed to read model: %s\r\n", kModelPath);
        vTaskSuspend(nullptr);
    }

    printf("TASK1: Model load done\r\n");
    fflush(stdout);
    //////////////////////////////////

    const tflite::Model* model_data = tflite::GetModel(model.data());
    flatbuffers::Verifier v(model.data(), model.size());
    if (!tflite::VerifyModelBuffer(v)) {
        printf("TASK1: VerifyModelBuffer FAILED (not a valid TFLite flatbuffer)\r\n");
    }
    printf("TASK1: model->version() = %lu, expected = %d\r\n",
        model_data->version(), TFLITE_SCHEMA_VERSION);

    /////////// Interprete ///////////
    tflite::MicroErrorReporter error_reporter;

    // efficientnet-edgetpu-S_quant
    tflite::MicroMutableOpResolver<1> resolver;
    resolver.AddCustom(kCustomOp, RegisterCustomOp());
    
    // mobilenet_v2_1.0_224_quant
    // tflite::MicroMutableOpResolver<2> resolver;
    // resolver.AddCustom(kCustomOp, RegisterCustomOp());
    // resolver.AddCustom(kPosenetDecoderOp, RegisterPosenetDecoderOp());
    
    // tflite::MicroMutableOpResolver<7> resolver;
    // resolver.AddConv2D();
    // resolver.AddDepthwiseConv2D();
    // resolver.AddSoftmax();
    // resolver.AddMean();
    // resolver.AddQuantize();
    // resolver.AddAdd();
    // resolver.AddFullyConnected();

    tflite::MicroInterpreter interpreter(model_data, resolver,
                                        tensor_arena1, kTensorArenaSize1, &error_reporter);
    
    size_t used_bytes = interpreter.arena_used_bytes();
    printf("Tensor Arena Usage: %u bytes (%.2f KB)\r\n", 
           used_bytes, static_cast<float>(used_bytes) / 1024.0f);
    fflush(stdout);

    //////// AllocateTensor /////////
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        printf("TASK1: AllocateTensors() failed\r\n");
        vTaskSuspend(nullptr);
    }

    used_bytes = interpreter.arena_used_bytes();
    printf("Tensor Arena Usage: %u bytes (%.2f KB)\r\n", 
           used_bytes, static_cast<float>(used_bytes) / 1024.0f);
    fflush(stdout);

    TfLiteTensor* input = interpreter.input(0);
    
    TfLiteTensor* t = interpreter.input(0);
    MicroPrintf("Input: type=%d, scale=%f, zero_point=%d, dims=%d %d %d %d",
                t->type, t->params.scale, t->params.zero_point,
                t->dims->data[0], t->dims->data[1],
                t->dims->data[2], t->dims->data[3]);

    TfLiteTensor* o = interpreter.output(0);
    MicroPrintf("Output: type=%d, scale=%f, zero_point=%d, dims=%d %d %d %d",
                o->type, o->params.scale, o->params.zero_point,
                o->dims->data[0], o->dims->data[1], o->dims->data[2], o->dims->data[3]);


    if (!LfsReadFile(kInputRawPath, tflite::GetTensorData<uint8_t>(input),
                    input->bytes)) {
        printf("TASK1: Failed to load input image\r\n");
        vTaskSuspend(nullptr);
    }
    //////////////////////////////////

    /////////// Inference ////////////
    printf("TASK1: Model invoke start\r\n");
    fflush(stdout);

    for (int n = 0; n < num_inferences; ++n) {
        printf("========================================\n");
        uint64_t start = TimerMillis();
        if (interpreter.Invoke() != kTfLiteOk) {
            printf("TASK1: Inference failed\r\n");
        } else {
            printf("TASK1: Model %d invoke done\r\n", n+1);
            fflush(stdout);
            // auto* output = interpreter.output(0);
            auto* output = interpreter.output(0);
            int8_t* output_data = output->data.int8;
            // 출력 텐서의 크기 (클래스 개수, ImageNet의 경우 1000)
            const int output_size = output->bytes;

            // 3. 가장 높은 점수를 가진 클래스 찾기
            int top_class_index = 0;
            int8_t max_score = -128;
            for (int i = 0; i < output->bytes; ++i) {
                if (output_data[i] > max_score) {
                    max_score = output_data[i];
                    top_class_index = i;
                }
            }
            accuracy_table.push_back(top_class_index);

            // 4. 최종 결과 출력
            uint64_t latency_ms = (TimerMillis() - start);
            // printf("Task 1 %dth latency: %.6f ms\r\n", n+1, (static_cast<float>(TimerMicros()) - start)/1000);
            times_ms.push_back(latency_ms);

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
    printf("=== Task 1 Performance Summary (TPU/MOBILENET) ===\r\n");
    printf("Average Latency   : %.3f s\r\n", avg/1000.0f);
    printf("Average Throughput: %.2f inferences/sec\r\n", avg_thr*1000.0f);
    printf("============================================\r\n");
    fflush(stdout);

    vTaskDelete(NULL);
    //////////////////////////////////
}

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
