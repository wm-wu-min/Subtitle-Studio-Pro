import os
from pathlib import Path
import subprocess


AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".aif", ".aiff")
MEDIA_EXTENSIONS = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v") + AUDIO_EXTENSIONS


def use_lrc_vocals(media_path, extension, enabled):
    """自动分离只用于音频文件生成 LRC。大写 V 排除专辑封面。"""
    if not enabled or extension.lower().lstrip(".") != "lrc" or Path(media_path).suffix.lower() not in AUDIO_EXTENSIONS:
        return False
    try:
        video = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "V", "-show_entries", "stream=index",
            "-of", "csv=p=0", str(media_path)
        ])
    except (OSError, subprocess.CalledProcessError):
        print("[音轨] 无法确认文件为纯音频，跳过 Demucs")
        return False
    return not video.strip()


def run_ffmpeg(command, seconds, progress):
    """读取实际输出时间。进度回调请求停止时同步结束子进程。"""
    if not progress:
        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return
    command = [command[0], "-progress", "pipe:1", "-stats_period", "0.15", "-nostats", *command[1:]]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace") as process:
        try:
            for line in process.stdout:
                if line.startswith("out_time_us="):
                    value = line.partition("=")[2].strip()
                    if seconds > 0 and value.isdigit():
                        progress(min(0.99, int(value) / 1e6 / seconds))
                    else:
                        progress(0)
        except BaseException:
            process.kill()
            raise
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    progress(1)


class AudioExtractor:
    """负责从视频文件中提取音频并转换为模型适配的格式"""

    def __init__(self):
        self._check_ffmpeg()

    def _check_ffmpeg(self):
        try:
            subprocess.run(['ffmpeg', '-version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            print("[INFO] FFmpeg 检测成功。")
        except FileNotFoundError:
            raise EnvironmentError("未找到 FFmpeg。请确保已安装 FFmpeg 并添加到环境变量。")

    def extract(self, video_path, output_audio_path, progress=None):
        """
        提取 16kHz 的单声道 WAV 音频
        """
        print(f"[{__name__}] 正在从 {video_path} 提取音频...")

        if os.path.exists(output_audio_path):
            os.remove(output_audio_path)

        command = [
            'ffmpeg', '-nostdin', '-v', 'error',
            '-i', video_path,
            '-vn',  # 禁用视频
            '-acodec', 'pcm_s16le',  # 16位 PCM 编码
            '-ar', '16000',  # 采样率 16kHz
            '-ac', '1',  # 单声道
            output_audio_path,
            '-y'  # 覆盖输出文件
        ]

        seconds = 0
        if progress:
            try:
                seconds = float(subprocess.check_output([
                    "ffprobe", "-v", "error", "-show_entries", "format=duration",
                    "-of", "csv=p=0", str(video_path)
                ]))
            except (ValueError, OSError, subprocess.CalledProcessError):
                pass
        try:
            run_ffmpeg(command, seconds, progress)
            print(f"[{__name__}] 音频提取完成: {output_audio_path}")
            return output_audio_path
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] FFmpeg 提取失败。")
            raise
