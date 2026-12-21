import pysubs2
import os


def _time_ms(segment):
    start = round(segment["start"] * 1000)
    return start, max(start + 1, round(segment["end"] * 1000))


class SubtitleGenerator:
    """全面升级的字幕渲染引擎，支持 ASS, SRT, VTT, LRC 格式生成"""

    def _hex_to_color(self, hex_str):
        hex_str = hex_str.lstrip('#')
        if len(hex_str) != 6: return pysubs2.Color(255, 255, 255)
        r, g, b = tuple(int(hex_str[i:i + 2], 16) for i in (0, 2, 4))
        return pysubs2.Color(r, g, b)

    def generate_ass(self, segments, output_path, main_size, sub_size, primary_hex, outline_hex, preset):
        """生成支持高级视觉排版的 ASS 视频字幕"""
        subs = pysubs2.SSAFile()
        c_primary = self._hex_to_color(primary_hex)
        c_outline = self._hex_to_color(outline_hex)

        border_style, outline_w, shadow_w, margin_v, font_name = 1, 2, 1, 15, "微软雅黑"
        if preset == "Netflix 质感":
            font_name, outline_w, shadow_w, margin_v = "黑体", 0, 2, 25
        elif preset == "高亮大字":
            font_name, outline_w, shadow_w, margin_v = "黑体", 4, 0, 20

        style = pysubs2.SSAStyle(fontname=font_name, fontsize=int(main_size), primarycolor=c_primary,
                                 outlinecolor=c_outline, borderstyle=border_style, outline=outline_w,
                                 shadow=shadow_w, alignment=pysubs2.Alignment.BOTTOM_CENTER, marginv=margin_v)
        subs.styles["Default"] = style

        for seg in segments:
            start_ms, end_ms = _time_ms(seg)

            main_text_fmt = f"{{\\fs{main_size}}}{seg.get('main_text', '')}"
            sub_text = seg.get('sub_text', '')
            final_text = main_text_fmt + (f"\\N{{\\fs{sub_size}}}{sub_text}" if sub_text else "")
            subs.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, text=final_text, style="Default"))

        subs.save(output_path)
        print(f"[{__name__}] 成功生成 ASS 字幕文件: {os.path.basename(output_path)}")

    def generate_srt(self, segments, output_path):
        """生成通用纯文本 SRT 字幕"""
        self._generate_text(segments, output_path, "srt")

    def generate_vtt(self, segments, output_path):
        """生成 Web 通用 VTT 字幕"""
        self._generate_text(segments, output_path, "vtt")

    def _generate_text(self, segments, output_path, fmt):
        subs = pysubs2.SSAFile()
        for seg in segments:
            start_ms, end_ms = _time_ms(seg)
            text = "\\N".join(line for line in (seg.get("main_text"), seg.get("sub_text")) if line)
            subs.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, text=text))
        subs.save(output_path, format=fmt)
        print(f"[{__name__}] 成功生成 {fmt.upper()} 字幕文件: {os.path.basename(output_path)}")

    def generate_lrc(self, segments, output_path):
        """🌟 新增：生成各大音乐播放器通用的动感 LRC 歌词文件"""
        with open(output_path, 'w', encoding='utf-8') as f:
            for seg in segments:
                # 先舍入到百分秒再进位，避免出现 [00:60.00]。
                minutes, remainder = divmod(round(seg["start"] * 100), 6000)
                seconds, fraction = divmod(remainder, 100)
                timestamp = f"[{minutes:02d}:{seconds:02d}.{fraction:02d}]"
                for key in ("main_text", "sub_text"):
                    line = " ".join(seg.get(key, "").split())
                    if line:
                        f.write(f"{timestamp}{line}\n")

        print(f"[{__name__}] 成功生成 LRC 歌词文件: {os.path.basename(output_path)}")
