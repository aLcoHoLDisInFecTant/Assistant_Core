# DesktopAssistantCore

桌面 AI 助理骨架实现，能力：

1. 基于 LLM 的对话与短期记忆（滑动窗口）
2. 麦克风输入检测（VAD）、ASR 语音识别与回复
3. TTS 情感语音合成与扬声器播放
4. 指定窗口屏幕截图、OCR 文本识别与分析
5. 图像理解（Image Captioning）
6. 基于 Milvus 的长期记忆存储与检索

## 系统架构

### 事件驱动（TypedEventEmitter）

- 事件总线：`event/event_emitter.py`
  - `on(event_key)(listener)` 注册监听器（同步函数或 async 函数）
  - `emit(event)` 触发事件
  - 内部用线程池执行同步监听器，用独立 asyncio loop 执行异步监听器
- 事件协议：
  - `event/registry.py`：事件 key 统一注册
  - `event/events.py`：核心事件数据模型（Pydantic）

### 数据流（主链路）

**语音对话链路**

1. `devices/microphone.py` 通过 webrtcvad 检测语音段落，产出 WAV bytes
2. 触发 `device.microphone.vad`
3. `pipeline/asr.py` 进行识别（HTTP 或 OpenAI Transcribe），产出文本
4. 触发 `pipeline.asr`
5. `pipeline/llm.py` 基于短期记忆 + 检索到的长期记忆生成回复
6. 触发 `pipeline.llm`
7. `pipeline/tts.py` 合成语音（HTTP 或 OpenAI TTS）
8. 触发 `pipeline.tts`
9. `devices/speaker.py` 播放音频

**视觉理解链路**

1. 触发 `system.screen_analyze_request`（例如 `/screen 记事本`）
2. `devices/screen/*` 截取指定窗口（Windows）或全屏（Linux）
3. 触发 `device.screen.captured`
4. `pipeline/ocr.py` 识别文字（HTTP）
5. 若 OCR 低置信度或空文本，则走 `pipeline/imgcap.py` 图像理解
6. 结果统一回到 `handle_user_text()` 进入 LLM 回复链路

### 记忆系统

- 短期记忆：`memory/short_term.py`
  - 滑动窗口存储最近 N 条对话消息，用于 LLM 上下文
- 长期记忆：`pipeline/memory_store.py`
  - 使用 OpenAI Embeddings 生成向量
  - 使用 Milvus 存储 `{text, subject, vector}` 并支持相似度检索

## 配置

全部通过环境变量配置（见 `config.py`），最小可用配置：

- `OPENAI_API_KEY`：OpenAI Key（LLM/可选 ASR/可选 TTS/可选 ImgCap/Embeddings）
- `OPENAI_BASE_URL`：OpenAI Base URL（可选，用于第三方兼容接口，例如 `https://api.zhizengzeng.com/v1`）
- `ASR_MODE`：`openai` 或 `http`
- `TTS_MODE`：`openai` 或 `http`
- `OCR_HTTP_URL`：OCR 服务地址（必填）
- `IMGCAP_MODE`：`openai_vision` 或 `http`
- `MILVUS_HOST` / `MILVUS_PORT`：Milvus 地址

HTTP 模式下建议的返回格式：

- ASR：`POST ASR_HTTP_URL`，返回 JSON：`{"transcript": "..."}`
- OCR：`POST OCR_HTTP_URL`，返回 JSON：`{"text": "...", "avg_confidence": 0.0}`
- ImgCap：`POST IMGCAP_HTTP_URL`，返回 JSON：`{"caption": "..."}`
- TTS：`POST TTS_HTTP_URL`，返回二进制音频（默认 wav）

## 运行

1. 安装依赖：

```bash
pip install -r ZerolanDesktopAssistantCore/requirements.txt
```

1. 设置环境变量并运行：

```bash
set OPENAI_API_KEY=YOUR_KEY
set OPENAI_BASE_URL=https://api.zhizengzeng.com/v1
set ASR_MODE=openai
set TTS_MODE=openai
set OCR_HTTP_URL=http://127.0.0.1:18080/ocr
set IMGCAP_MODE=openai_vision
set MILVUS_HOST=127.0.0.1
set MILVUS_PORT=19530

python -m ZerolanDesktopAssistantCore.main
```

也可以使用 `.env` 文件（推荐本地开发用）：

1. 复制 `ZerolanDesktopAssistantCore/.env.template` 为 `ZerolanDesktopAssistantCore/.env`
2. 在 `.env` 里填写 `OPENAI_BASE_URL` 与 `OPENAI_API_KEY`
3. 运行 `python -m ZerolanDesktopAssistantCore.main`

## 语音转文本测试

如果你想只测试“麦克风 VAD + ASR 语音转文本”，并把识别结果直接打印出来：

```bash
python -m ZerolanDesktopAssistantCore.voice_test
```

## 语音问答测试

如果你想测试“麦克风 → ASR → LLM → TTS → 扬声器播放”，并在终端里同时看到转写文本与回答文本：

```bash
python -m ZerolanDesktopAssistantCore.voice_qa_test
```

## 视觉链路测试（截图 / OCR / 图像理解）

列出当前可用的窗口标题（Windows）：

```bash
python -m ZerolanDesktopAssistantCore.vision_test --list-titles
```

对指定窗口截图并测试 OCR 与图像理解：

```bash
python -m ZerolanDesktopAssistantCore.vision_test --title "记事本"
```

## 使用方式

- 语音输入：默认开启麦克风 VAD，检测到一句话结束会自动识别并回复
- 命令：
  - `/screen <窗口标题>`：截图并进行 OCR/图像理解后让 LLM 分析
  - `/remember <文本>`：手动写入长期记忆
  - `/clear`：清空短期对话记忆
