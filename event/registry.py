class EventKeyRegistry:
    class System:
        SHUTDOWN = "system.shutdown"
        SCREEN_ANALYZE_REQUEST = "system.screen_analyze_request"

    class Device:
        MICROPHONE_VAD = "device.microphone.vad"
        SCREEN_CAPTURED = "device.screen.captured"

    class Pipeline:
        ASR = "pipeline.asr"
        LLM = "pipeline.llm"
        TTS = "pipeline.tts"
        OCR = "pipeline.ocr"
        IMG_CAP = "pipeline.img_cap"
