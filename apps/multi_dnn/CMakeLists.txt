# Multi-DNN FreeRTOS 프로젝트용 CMakeLists.txt
# coralmicro/apps/multi_dnn/ 디렉토리에 위치

set(multi_dnn_SOURCES 
    main.cc
    # main_tpu.cc
    # main_bert_mcu.cc
    # main_bert_tpu.cc
)

set(multi_dnn_LINK_LIBRARIES
    libs_base-m7_freertos
    libs_jpeg_m7
    libs_tensorflow-m7
)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mcpu=cortex-m7 -D__CORTEX_M=7")

add_executable_m7(multi_dnn
    ${multi_dnn_SOURCES}
    DATA
    # ${PROJECT_SOURCE_DIR}/models/person_detect_model.tflite
    # ${PROJECT_SOURCE_DIR}/models/trained_lstm_int8.tflite
    # ${PROJECT_SOURCE_DIR}/models/ssd_mobilenet_v1_coco_quant_no_nms.tflite
    # ${PROJECT_SOURCE_DIR}/models/mcunet-320kb-1mb_imagenet.tflite
    
    # ${PROJECT_SOURCE_DIR}/models/banana_int8_224_0.raw
    # ${PROJECT_SOURCE_DIR}/models/mcu/efficientnet-edgetpu-S_quant.tflite
    # ${PROJECT_SOURCE_DIR}/models/tpu/efficientnet-edgetpu-S_quant_edgetpu.tflite
    
    ${PROJECT_SOURCE_DIR}/models/banana_int8_224_1.raw
    # ${PROJECT_SOURCE_DIR}/models/mobilenet_v1_1.0_224_quant.tflite
    ${PROJECT_SOURCE_DIR}/models/mobilenet_v2_1.0_224_quant.tflite
    # ${PROJECT_SOURCE_DIR}/models/mobilenet_v1_1.0_224_quant_edgetpu.tflite # new
)

target_include_directories(multi_dnn PUBLIC
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/libs
    ${CMAKE_SOURCE_DIR}/third_party
    ${CMAKE_SOURCE_DIR}/third_party/tflite-micro  # <- tflite-micro 헤더 경로
)

target_link_libraries(multi_dnn
    ${multi_dnn_LINK_LIBRARIES}
)