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
#include "third_party/tflite-micro/tensorflow/lite/schema/schema_generated.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/all_ops_resolver.h"
#include "third_party/tflite-micro/tensorflow/lite/micro/micro_error_reporter.h"

#include "third_party/freertos_kernel/include/FreeRTOS.h"
#include "third_party/freertos_kernel/include/task.h"

#include <cstdio>
#include <vector>
#include <cstring>
#include <cstdint>
#include <numeric>

// Runs MobileBERT NLP model on the Edge TPU.
// 1. Loads the compiled MobileBERT model.
// 2. Loads a pre-processed binary input file containing tokenized text.
// 3. Runs inference and prints the output embedding.

namespace coralmicro {
namespace {

constexpr int kAppTaskPriority = tskIDLE_PRIORITY + 1;

constexpr int kTensorArenaSize = 10 * 1024 * 1024;
STATIC_TENSOR_ARENA_IN_SDRAM(tensor_arena, kTensorArenaSize);

constexpr char kModelPath[] =
    "/models/bert_practical/mobilebert_qa_squad_int8_static_edgetpu.tflite";
constexpr char kInputRawPath[] = "/models/bert_practical/mobilebert_qa_input.raw";

// ✅ 모델 컴파일 시 사용했던 시퀀스 길이와 동일해야 합니다.
constexpr int kSequenceLength = 64; // 128에서 문제가 발생했다면 96으로 줄여서 시도하세요.

int ArgMax(const TfLiteTensor* tensor) {
    if (!tensor || !tensor->data.int8) return -1;
    int8_t max_val = -128;
    int max_idx = -1;
    for (int i = 0; i < tensor->bytes; ++i) {
        if (tensor->data.int8[i] > max_val) {
            max_val = tensor->data.int8[i];
            max_idx = i;
        }
    }
    return max_idx;
}

[[noreturn]] void MainTask(void* param) {
    const int num_inferences = 1;
    std::vector<float> latencies_ms;
    latencies_ms.reserve(num_inferences);

    // 태스크 시작 전 안정화를 위해 잠시 대기
    vTaskDelay(pdMS_TO_TICKS(1000));

    printf("MobileBERT NLP Example Started\r\n");
    fflush(stdout);

    // TPU 컨텍스트 가져오기
    auto tpu_context =
        EdgeTpuManager::GetSingleton()->OpenDevice(PerformanceMode::kMax);
    if (!tpu_context) {
        printf("Failed to get TPU context.\r\n");
        vTaskSuspend(nullptr);
    }
    printf("TPU context is ready.\r\n");
    fflush(stdout);

    // 모델 파일 읽기
    std::vector<uint8_t> model;
    if (!LfsReadFile(kModelPath, &model)) {
        printf("Failed to read model: %s\r\n", kModelPath);
        vTaskSuspend(nullptr);
    }
    printf("Model file read successfully.(%p)\r\n", tpu_context);
    fflush(stdout);

    // TFLite-Micro 인터프리터 준비
    const tflite::Model* model_data = tflite::GetModel(model.data());
    if (model_data->version() != TFLITE_SCHEMA_VERSION) {
        printf("Model schema version %lu is not equal to supported version %d.\r\n",
               model_data->version(), TFLITE_SCHEMA_VERSION);
        vTaskSuspend(nullptr);
    }

    tflite::MicroErrorReporter error_reporter;
    
    // MobileBert in qa model
    tflite::MicroMutableOpResolver<5> resolver;
    
    // 1. Edge TPU에서 실행되는 부분
    printf("Adding custom op\n");
    resolver.AddCustom(kCustomOp, RegisterCustomOp());
    printf("Added custom op\n");

    // 2. CPU에서 실행되는 부분
    resolver.AddCast();
    resolver.AddGather();
    resolver.AddQuantize();
    resolver.AddReshape();

    tflite::MicroInterpreter interpreter(model_data, resolver,
                                        tensor_arena, kTensorArenaSize, &error_reporter);
    printf("Interpreter created.\r\n");
    fflush(stdout);
    
    if (interpreter.AllocateTensors() != kTfLiteOk) {
        printf("AllocateTensors() failed\r\n");
        vTaskSuspend(nullptr);
    }
    printf("Tensors allocated. Arena Usage: %u bytes\r\n", interpreter.arena_used_bytes());
    fflush(stdout);

    // MobileBERT 입력 처리
    if (interpreter.inputs_size() != 3) {
        printf("Error: Model should have 3 inputs, but it has %d\r\n", interpreter.inputs_size());
        vTaskSuspend(nullptr);
    }

    TfLiteTensor* input_ids_tensor = interpreter.input(0);
    TfLiteTensor* input_mask_tensor = interpreter.input(1);
    TfLiteTensor* input_type_ids_tensor = interpreter.input(2);

    size_t total_input_bytes = input_ids_tensor->bytes + input_mask_tensor->bytes + input_type_ids_tensor->bytes;
    std::vector<uint8_t> input_data_raw(total_input_bytes);
    if (!LfsReadFile(kInputRawPath, input_data_raw.data(), total_input_bytes)) {
        printf("Failed to load input data: %s\r\n", kInputRawPath);
        vTaskSuspend(nullptr);
    }

    uint8_t* buffer_ptr = input_data_raw.data();
    memcpy(tflite::GetTensorData<int8_t>(input_ids_tensor), buffer_ptr, input_ids_tensor->bytes);
    buffer_ptr += input_ids_tensor->bytes;
    memcpy(tflite::GetTensorData<int8_t>(input_mask_tensor), buffer_ptr, input_mask_tensor->bytes);
    buffer_ptr += input_mask_tensor->bytes;
    memcpy(tflite::GetTensorData<int8_t>(input_type_ids_tensor), buffer_ptr, input_type_ids_tensor->bytes);
    
    printf("Input tensors populated successfully.\r\n");
    fflush(stdout);

    // 추론 반복 실행
    printf("Starting %d inferences...\r\n", num_inferences);
    fflush(stdout);
    for (int i = 0; i < num_inferences; ++i) {
        float start_time = static_cast<float>(TimerMicros());
        if (interpreter.Invoke() != kTfLiteOk) {
            printf("Inference failed at iteration %d\r\n", i);
            vTaskSuspend(nullptr);
        }
        float end_time = static_cast<float>(TimerMicros());
        float latency = (end_time - start_time) / 1000.0f;
        latencies_ms.push_back(latency);
        printf("Inference %d finished in %.2f ms\r\n", i + 1, latency);
        taskYIELD();
    }

    printf("\n=========== Q&A Result ===========\r\n");
    
    // Q&A 모델은 2개의 출력을 가집니다 (start_logits, end_logits)
    if (interpreter.outputs_size() != 2) {
        printf("Error: Q&A model should have 2 outputs, but it has %d\r\n", interpreter.outputs_size());
        vTaskSuspend(nullptr);
    }

    TfLiteTensor* start_logits_tensor = interpreter.output(0);
    TfLiteTensor* end_logits_tensor = interpreter.output(1);

    // 각 출력에서 가장 높은 점수를 가진 인덱스를 찾습니다.
    int start_index = ArgMax(start_logits_tensor);
    int end_index = ArgMax(end_logits_tensor);

    printf("Predicted Answer Token Indices:\r\n");
    printf("Start Index: %d\r\n", start_index);
    printf("End Index:   %d\r\n", end_index);
    printf("==================================\r\n");
    fflush(stdout);

    // 성능 요약
    float sum_latencies = std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0f);
    float avg_latency = latencies_ms.empty() ? 0.0f : sum_latencies / latencies_ms.size();

    printf("\n--- Performance Summary ---\r\n");
    printf("Total Inferences: %d\r\n", num_inferences);
    printf("Average Latency: %.2f ms\r\n", avg_latency);
    if (avg_latency > 0) {
        printf("Frames Per Second: %.2f FPS\r\n", 1000.0f / avg_latency);
    }
    printf("---------------------------\r\n");
    fflush(stdout);
    
    LedSet(Led::kUser, true);
    vTaskSuspend(nullptr);
}

}  // namespace
}  // namespace coralmicro

extern "C" void app_main(void* param) {
  (void)param;
  // ✅ 핵심 수정: 스택 크기를 * 8 에서 * 32 로 늘려서 스택 오버플로우 방지
  xTaskCreate(coralmicro::MainTask, "MainTask", configMINIMAL_STACK_SIZE * 100,
              nullptr, coralmicro::kAppTaskPriority, nullptr);
}