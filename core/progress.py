"""把实际启用的处理步骤分配到同一条进度条上。"""


class SubtitleProgress:
    def __init__(self, languages, vocals, correct, review, report):
        weights = {"音频": 20 if vocals else 4, "听写": 35, "切分": 1}
        if correct:
            weights["校对听写"] = 15
        for lang in languages:
            weights[lang + "翻译"] = 30
            if review:
                weights[lang + "复核"] = 20
        weights["导出"] = 2
        self.ranges = {}
        total = sum(weights.values())
        offset = 0
        for name, weight in weights.items():
            self.ranges[name] = (offset / total, weight / total)
            offset += weight
        self.report = report
        self.value = 0.0

    def update(self, stage, done, total, label=None):
        start, width = self.ranges[stage]
        fraction = min(1, max(0, done / max(1, total)))
        # 重试、回退 CPU 时不倒退，写盘成功后再由调用方报告 100%。
        self.value = max(self.value, min(0.999, start + width * fraction))
        self.report(self.value, label or f"{stage} {done}/{total}")
