# Subtitle Studio Pro

用一个本地队列处理视频字幕、双语歌词和音轨分离。Whisper 负责听写与词级时间戳，本地模型负责校对和翻译。首次准备模型需要联网，媒体文件在本机处理。

| 想做什么 | 如何设置 |
| --- | --- |
| 给视频加中外双语字幕 | 选择「字幕翻译」，设置主、副语言，导出 ASS、SRT 或 VTT |
| 制作双语歌词 | 导入音频，选择 LRC，主字幕设为中文，副字幕设为源语言 |
| 单独导出人声、吉他或鼓 | 选择「分离音轨」，使用预设或从十个声部中勾选 |
| 取出视频里的不同语言配音 | 选择「分离音轨」中的「提取文件自带的所有音轨」 |

## 安装

### 1. 基础环境

建议使用 Python 3.10 或 3.11 的独立虚拟环境。将 FFmpeg 和 FFprobe 加入 PATH。

### 2. 克隆仓库与安装依赖

```bash
git clone https://github.com/wm-wu-min/Subtitle-Studio-Pro.git
cd Subtitle-Studio-Pro
pip install -r requirements.txt
```

**从旧版升级**时，若环境内已安装 CPU 版 `onnxruntime`，在 Windows x64 或 Linux x86_64 上先执行 `python -m pip uninstall -y onnxruntime`，再安装本项目依赖。GPU 版同样提供 CPU 后端，两种包共用模块名，应只安装一种。详见 [ONNX Runtime 安装说明](https://onnxruntime.ai/docs/get-started/with-python.html)。

使用 NVIDIA 加速时需要带 CUDA 的 PyTorch。人声细分使用 ONNX Runtime 1.23.2，需匹配 CUDA 12 和 cuDNN 9。项目会先导入 PyTorch 以加载对应的动态库。参见 [CUDA 执行器兼容说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)。

### 3. 安装本地翻译后端

翻译 GGUF 模型需要 llama-cpp-python。请根据 Python 版本及本机 CUDA 环境选用匹配的构建。

```bash
# 示例：针对 CUDA 12.1+ 的安装命令
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121
```

基础机翻和独立分轨均可跳过此步。

### 4. 模型准备

* **Whisper 模型**：首次运行时自动下载到 `models/whisper/`（可在 GUI 设置中切换 small / medium / large）。
* **分轨模型**按需下载到 `models/demucs/`，校验 SHA-256 后在本地运行。自动提取 LRC 人声用约 80 MiB。独立分轨的 6 轨模型约 52 MiB，10 轨所需的三个模型合计约 262 MiB，2 或 4 轨的高质量模型合计约 321 MiB。离线使用前应准备对应权重。
* **翻译大模型 (GGUF)**：将下载好的 GGUF 模型放入 `models/Gemma4-e4b/`（默认读取 `gemma-4-E4B-it-Q4_K_M.gguf`），或在 GUI 设置中手动指定路径。
* **基础机翻模型**：使用 `Helsinki-NLP/opus-mt-en-zh`，首次使用自动下载到 `models/huggingface/`。

## 使用方法

在项目目录运行 `python gui_main.py`。主窗口左侧是文件队列，右侧是任务参数，底部显示输出目录和处理按钮。

1. 队列为空时可先设默认参数。将文件拖入窗口，或按 `Ctrl+O` 多选影音文件。
2. 选中左侧文件，在右侧切换「字幕翻译」或「分离音轨」。每个文件独立保留两种模式的参数。点击「应用到全部」可将当前参数复制给其余待处理文件。
3. 字幕任务可设置翻译风格和两行语言。选择 ASS 时可以设置字号、文字和描边颜色。分轨任务可以选择分离质量及「仅用 CPU」。
4. 在底部更改输出目录，点击「开始处理」或按 `Ctrl+Enter`。队列按顺序执行。每行显示当前步骤和完成百分比，点击「打开结果」查看导出目录。
5. 点击「停止处理」后，程序会等待当前分块或推理返回并清理临时文件。再次开始时跳过已完成的项目。重新生成同名字幕会覆盖旧字幕。分轨目录会自动编号。

### 全局设置

顶栏可选择 Whisper 听写模型。在右上角「偏好设置」中选择 GGUF 模型、编辑词表与提示词，或调整上下文参考和校对选项。

* “上下文参考”默认 30%。已有设置按原滑块位置迁移，原来 10 档对应 100%，关闭对应 0%。0% 逐句处理并停用听写校对。100% 尽量参考完整听写结果。它用于听写后的校对、翻译和复核，Whisper 仍按自己的音频窗口解码。
* 参考范围按切分后的总段数乘百分比向上取整，包含当前处理的行。开启后有邻句时至少参考一条。100 段设为 30% 时，每组可见 30 段，靠近开头或结尾时由另一侧补足。每次只生成当前组的译文，一组最多 7 行。超过模型容量时优先裁掉最远的参考段，遇到缺行、重号或截断会缩小分组重试。
* 参考词表可填专有名词、俚语和容易听错的词，用逗号或顿号隔开。支持“原词=译法”，例如 “銀河鉄道=银河铁道、終電=末班车”。Whisper 只接收原词，翻译模型能看到译法。词表保存在全局设置里，换作品时请检查是否仍适用。
* “校对听写原文”默认关闭。开启后，模型根据语法和上下文提出短词替换。程序检查读音相似度或参考依据，日语用 pykakasi 辅助判断近音。修正后的原文也会用作双语字幕的源语言行。错听严重时仍需人工核对。
* “复核译文”默认开启，逐行对照初译与原文，检查语义、漏译、重复及日文假名残留。异常行会单独重试。仍无法获得可用译文时保留原文并在日志中标出时间。复核会增加本地推理时间。基础机翻跳过上下文、听写校对和复核。
* “Demucs 人声分离”开关只控制字幕翻译中的自动分离，默认开启。仅当纯音频导出 LRC 时生效。视频输入、ASS、SRT 和 VTT 均跳过 Demucs，包括选择“诗意歌词”时。视频听写和翻译本身仍可能使用显卡。

**进度条**按启用的阶段和目标语言分配。音频提取、分离和听写跟随处理时间或帧数，校对、翻译和复核按完成行数推进。等待模型时不会按时间虚增进度。文件写入成功后显示 100%。

### 单独导出音轨

选中队列中的文件，点击右侧「分离音轨」。分轨任务会跳过听写和翻译。

| 分离方式 | 输出内容 |
| --- | --- |
| 人声 + 伴奏 | 人声和伴奏各一份，伴奏由鼓、贝斯和其他声部相加得到 |
| 人声 + 鼓 + 贝斯 + 其他 | 四份独立的音频文件 |
| 6 轨 | 人声、鼓、吉他、钢琴、贝斯、其他 |
| 10 轨 | 主唱、和声、吉他、钢琴、贝斯、底鼓、军鼓、通鼓、镲片、其他 |
| 自定义分轨 | 从上述 10 轨中勾选任意 1 至 10 轨。只选吉他和贝斯时，会跳过人声和鼓组细分 |
| 提取文件自带的所有音轨 | FFmpeg 按文件里的音轨顺序分别导出，保留原采样率和声道数，跳过 Demucs |

**分离质量**只影响独立 AI 分轨。快速适合先试听，标准为默认档，高质量会花费更多时间。导出格式均为 44.1 kHz、24 位立体声 WAV。

| 质量 | 分块重叠 | 2 轨、4 轨 | 6 轨、10 轨、自定义 |
| --- | --- | --- | --- |
| 快速 | 10% | HTDemucs | HTDemucs 6s |
| 标准 | 25% | HTDemucs | HTDemucs 6s |
| 高质量 | 50% | 依次运行 HTDemucs FT 的四个专用模型 | HTDemucs 6s 做两次错位推理并取平均 |

10 轨以 [Demucs](https://github.com/facebookresearch/demucs) 的 6 轨输出为基础，用 [KARA 2](https://huggingface.co/musetric/uvr-mdxnet-kara2-onnx) 将人声拆成主唱和和声，用 [DrumSep](https://github.com/inagoy/drumsep) 的[鼓组权重](https://huggingface.co/vincewin/drumsep/blob/main/49469ca8.th) 将鼓拆成四轨。同一首歌里的主唱与和声、吉他与钢琴可能相互串音。原曲中没有的乐器可能只剩很轻的残响。所有选中轨道一起做防削波衰减，便于对齐混音。

**显存保护**适用于基础分轨、人声细分和鼓组细分。三个阶段依次运行，每次只把当前分块交给 GPU。每个模型开始前重新检查显存，低于 3 GiB 就用 CPU。若推理中显存不足，仅用 CPU 重跑当前模型，已完成的声部会保留。人声细分将 ONNX Runtime 的显存池上限设为 2 GiB，驱动和算子还可能占用额外显存。CUDA 执行器不可用时，该步骤自动改用 CPU。

任务进度会显示当前阶段和设备。开启“仅用 CPU”后，所有分离阶段都会跳过 GPU。长文件仍会占用较多系统内存，十轨 WAV 每分钟共约 151 MiB。

输出目录里会创建“文件名.音轨”文件夹，同名时自动编号。中途停止或失败时清理临时结果。独立分轨不受字幕翻译里的自动分离开关影响。

### 分行和时间轴

每行原文按约 20 个全角字或 40 个半角字符、6 秒以内切分。单个拉长的唱词可保留完整时长。缺失或异常的词时间戳会在原片段内按文字位置估算。识别模型漏唱词或整段时间偏移时，切分无法恢复缺失的声音信息。更改设置后请重新处理原始影音，已有字幕不会自动更新。

可运行 `python -m unittest discover -s tests -v` 检查分离、补听、切分、上下文、纠错、复核和导出。单元测试无需加载模型权重。

## 代码布局

`gui_main.py` 负责启动，`ui/` 只在 Tk 主线程操作控件。队列启动时将文件和参数保存为任务快照，后台通过消息队列回传进度。配置保存在本机的 `config.json`。遇到处理错误可查看 `error_log.txt`。

代码采用 Python 3.10 语法。仓库中的 `pyproject.toml` 统一了 Ruff 的导入排序和格式化设置。

```
Subtitle-Studio-Pro/
├── ui/
│   ├── application.py         # 主窗口、队列及后台消息
│   ├── design.py              # 色板、字体、图标和通用组件
│   ├── queue_view.py          # 空队列、文件卡片和进度条
│   ├── inspector.py           # 单文件参数与批量应用
│   └── settings.py            # 偏好设置窗口
├── core/
│   ├── config.py              # 路径、配置迁移和写入
│   ├── jobs.py                # 任务参数与校验
│   ├── pipeline.py            # 处理队列、听写、翻译和导出
│   ├── media.py               # 文件信息与封面预览
│   ├── compute.py             # 分轨设备选择和显存回退
│   ├── audio_extractor.py     # 音轨提取 (FFmpeg)
│   ├── audio_tracks.py        # 独立分轨、保留源文件内置音轨
│   ├── progress.py            # 按实际启用步骤分配任务进度
│   ├── vocals.py              # Demucs 人声分离及采样率转换
│   ├── stem_models.py         # 分轨权重下载与校验
│   ├── stem_refinement.py     # 细分人声和鼓组
│   ├── speech_recognizer.py   # Whisper 语音识别 (词级时间戳)
│   ├── segmentation.py        # 按词时间戳、停顿、长度和时长分行
│   ├── translator.py          # 翻译引擎 (GGUF 大模型 / 基础机翻)
│   ├── translation_blocks.py  # 分组、读音校验、按编号翻译和复核
│   └── subtitle_generator.py  # 字幕生成 (ASS/SRT/VTT/LRC)
├── gui_main.py                # 主程序入口 (CustomTkinter)
├── config.json                # 本机偏好设置
├── requirements.txt           # 依赖清单
├── icon.ico / icon.svg        # 应用图标
├── input/                     # (运行时生成) 待处理媒体目录
├── output/                    # (运行时生成) 字幕/歌词导出目录
├── workspace/                 # (运行时生成) 临时音频和工作文件
└── models/                    # (不入库) 本地模型
    ├── Gemma4-e4b/            # GGUF 大语言模型
    ├── whisper/               # Whisper 权重
    ├── demucs/                # HTDemucs、KARA 2 和 DrumSep 权重
    └── huggingface/           # HuggingFace 模型缓存
```

## 许可证

本项目基于 [MIT License](LICENSE) 开源。欢迎提交 Issue 和 Pull Request！
