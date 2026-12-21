# 🎬 Subtitle Studio Pro

**Subtitle Studio Pro** 是一款极其强大的本地化 AI 视频/音频翻译与字幕生成工具。

它使用 **Whisper 词级时间戳**切分字幕，并通过 **Gemma 等本地 GGUF 大模型**结合前后文翻译。

完全本地运行，保护隐私，拒绝机翻味！

## ✨ 核心特性

* 🧠 **大模型智能翻译**：原生支持本地加载 .gguf 大语言模型 (如 Gemma-4)。支持动态切换人设提示词（"自然口语"、"理工科严谨"、"诗意歌词"等）。
* ⏱️ **按词切轴**：按实际识别到的词起止时间、停顿、标点和字数分行，无标点的长句也会切分。主副字幕共用同一组时间点。
* 🎚️ **上下文参考**：可设置当前句前后各参考 0 到 10 段，帮助本地大模型判断词义与指代。也可单独开启源字幕纠错。
* 🎵 **支持纯音频与 LRC 动感歌词**：支持导入 .mp4, .mp3, .flac 等格式。可一键生成各大音乐播放器支持的 .lrc 双语滚动歌词。
* 🎨 **多种字幕格式导出**：支持 ASS (支持 Netflix 质感、B站等自定义高级排版)、SRT (通用纯文本)、VTT (Web通用) 以及 LRC。
* 🖥️ **现代化暗黑 GUI**：基于 CustomTkinter 打造的高级质感界面，支持进度条实时反馈与全局配置持久化。

## 🚀 安装指南

### 1. 基础环境

请确保你的电脑已安装 **Python 3.10+**，并且已配置 **FFmpeg** 环境变量（`ffmpeg -version` 可正常输出）。

### 2. 克隆仓库与安装依赖

```bash
git clone https://github.com/wm-wu-min/Subtitle-Studio-Pro.git
cd Subtitle-Studio-Pro
pip install -r requirements.txt
```

### 3. 安装 Llama-cpp-python (用于 GPU 加速本地大模型)

为了发挥 NVIDIA 显卡的全部性能极速运行 GGUF 模型，请安装带有 CUDA 支持的 llama-cpp-python：

```bash
# 示例：针对 CUDA 12.1+ 的安装命令
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
```

> 如果跳过此步，将无法使用"大模型风格"翻译（如自然口语、诗意歌词等），只能使用基础机翻。

### 4. 模型准备

* **Whisper 模型**：首次运行时自动下载到 `models/whisper/`（可在 GUI 设置中切换 small / medium / large）。
* **翻译大模型 (GGUF)**：将下载好的 GGUF 模型放入 `models/Gemma4-e4b/`（默认读取 `gemma-4-E4B-it-Q4_K_M.gguf`），或在 GUI 设置中手动指定路径。
* **基础机翻模型**：使用 `Helsinki-NLP/opus-mt-en-zh`，首次使用自动下载到 `models/huggingface/`。

## 🛠️ 使用方法

1. 运行主程序启动可视化界面：

   ```bash
   python gui_main.py
   ```

2. **配置大模型**：点击窗口右上方的 **“⚙️ 系统配置”**。
   * 选择你的本地 .gguf 模型路径（推荐使用 Gemma 系列）。
   * 用“上下文参考”滑块设置前后各参考几段。默认各 3 段，设为 0 关闭。旧版开关关闭时会保留关闭状态。参考段数越多，推理通常越慢。输入超出模型容量时会先减少最远的参考段。
   * 已知人名、地名或术语可以填入参考词表，用逗号隔开。Whisper 和翻译模型都会参考它。
   * 默认保留听写原文。开启“同时修正源字幕中的明显听错词”会多校对一次，只有在相邻原文或词表中找到替换词时才接受建议。请核对专有名词。基础机翻不使用上下文和源字幕校对。
3. **导入文件**：点击右上角 **"+ 导入影音"**（支持拖拽）。
4. **选择格式和风格**：生成双语歌词时，可选“LRC (音乐歌词)”和“诗意歌词 (感性)”，主字幕选“中文”，副字幕选“源语言”。
5. 点击 **"▶ 开始处理"**，静享极速的本地 AI 翻译！

### 分行和时间轴

每行原文按约 20 个全角字或 40 个半角字符、6 秒以内切分。单个拉长的唱词可保留完整时长。缺失或异常的词时间戳会在原片段内按文字位置估算。识别模型漏唱词或整段时间偏移时，切分无法恢复缺失的声音信息。更改设置后请重新处理原始影音，已有字幕不会自动更新。

可运行 `python -m unittest discover -s tests -v` 检查切分、上下文、纠错和导出。单元测试无需加载模型。

## 📂 项目目录结构

```
Subtitle-Studio-Pro/
├── core/                      # 核心识别与翻译引擎
│   ├── audio_extractor.py     # 音轨提取 (FFmpeg)
│   ├── speech_recognizer.py   # Whisper 语音识别 (词级时间戳)
│   ├── segmentation.py        # 按词时间戳、停顿、长度和时长分行
│   ├── translator.py          # 翻译引擎 (GGUF 大模型 / 基础机翻)
│   └── subtitle_generator.py  # 字幕生成 (ASS/SRT/VTT/LRC)
├── gui_main.py                # 主程序入口 (CustomTkinter)
├── config.json                # 用户配置文件（无敏感信息，随仓库提供）
├── requirements.txt           # 依赖清单
├── icon.ico / icon.svg        # 应用图标
├── input/                     # (运行时生成) 待处理媒体目录
├── output/                    # (运行时生成) 字幕/歌词导出目录
├── workspace/                 # (运行时生成) 缩略图等缓存
└── models/                    # (不入库) 本地模型
    ├── Gemma4-e4b/            # GGUF 大语言模型
    ├── whisper/               # Whisper 权重
    └── huggingface/           # HuggingFace 模型缓存
```

## 📜 许可证

本项目基于 [MIT License](LICENSE) 开源。欢迎提交 Issue 和 Pull Request！
