# Multi-DNN FreeRTOS 프로젝트용 CMakeLists.txt
# coralmicro/apps/bert/ 디렉토리에 위치

set(bert_SOURCES 
    main_bert_nonhead_mcu.cc
    # main_bert_nonhead_tpu.cc

    # main_bert_mcu.cc
    # main_bert_tpu.cc

    # main_emo_mcu.cc
    # main_bert_tpu.cc
)

set(bert_LINK_LIBRARIES
    libs_base-m7_freertos
    libs_jpeg_m7
    libs_tensorflow-m7
)

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -mcpu=cortex-m7 -D__CORTEX_M=7")


add_executable_m7(bert
    ${bert_SOURCES}
    DATA

    ${PROJECT_SOURCE_DIR}/models/bert_practical/mobilebert_quant_xs/mobilebert_input.raw
    ${PROJECT_SOURCE_DIR}/models/bert_practical/mobilebert_quant_xs/mobilebert_quant_xs2.tflite # mcu
    # ${PROJECT_SOURCE_DIR}/models/bert_practical/mobilebert_quant_xs/mobilebert_quant_xs2_edgetpu.tflite # tpu
    
    # ${PROJECT_SOURCE_DIR}/models/bert_practical/mobilebert_qa_input.raw
    # ${PROJECT_SOURCE_DIR}/models/bert_practical/mobilebert_qa_squad_int8_static.tflite # mcu
    # ${PROJECT_SOURCE_DIR}/models/bert_practical/mobilebert_qa_squad_int8_static_edgetpu.tflite # tpu

    # ${PROJECT_SOURCE_DIR}/models/bert_practical/mobilebert_emo_input.raw
    # ${PROJECT_SOURCE_DIR}/models/bert_practical/mobilebert_emo_label.txt
    # ${PROJECT_SOURCE_DIR}/models/bert_practical/emo_mobilebert_int8.tflite # mcu
    # ${PROJECT_SOURCE_DIR}/models/bert_practical//models/bert_practical/emo_mobilebert_int8_edgetpu.tflite # tpu
)

target_include_directories(bert PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/libs
    ${PROJECT_SOURCE_DIR}/third_party
)

target_link_libraries(bert
    ${bert_LINK_LIBRARIES}
)