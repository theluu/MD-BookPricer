"""Thước đo chung cho MỌI model (random, linear regression, LLM gốc, LLM đã fine-tune).

predictor: hàm nhận 1 mẫu (dict có 'prompt', 'price', 'title', 'details') và trả về giá dự đoán.
Các chỉ số:
  * Avg Error : trung bình |dự đoán - thật| (đô la) - dễ hiểu nhất.
  * RMSLE     : căn trung bình bình phương sai số log -> phạt theo TỶ LỆ: sách $5 đoán $10 bị phạt
                gần như sách $50 đoán $100.
  * Hit rate  : % mẫu 'xanh' (sai < $5 hoặc < 20%).

Lưu ý: repo gốc dùng ngưỡng 'xanh' = sai < $40, nhưng giá sách trung bình chỉ ~$30 nên ngưỡng đó
quá dễ (đoán bừa $20 cũng 'trúng'). Ở đây dùng $5 cho có ý nghĩa.
"""
from __future__ import annotations

import json
import math
import os
from typing import Callable

GREEN, ORANGE, RED = "green", "orange", "red"
_ANSI = {GREEN: "\033[92m", ORANGE: "\033[93m", RED: "\033[91m"}
_RESET = "\033[0m"


def color_for(error: float, truth: float) -> str:
    if error < 5 or error / truth < 0.2:
        return GREEN
    if error < 10 or error / truth < 0.4:
        return ORANGE
    return RED


class Tester:
    def __init__(self, predictor: Callable[[dict], float], data, title: str | None = None,
                 size: int = 300, verbose: bool = False):
        self.predictor = predictor
        self.data = data
        self.title = title or predictor.__name__.replace("_", " ").title()
        self.size = min(size, len(data))
        self.verbose = verbose
        self.guesses, self.truths, self.errors, self.sles, self.colors = [], [], [], [], []

    def run_datapoint(self, i: int) -> None:
        item = self.data[i]
        guess = max(0.0, float(self.predictor(item)))
        truth = float(item["price"])
        error = abs(guess - truth)
        sle = (math.log(truth + 1) - math.log(guess + 1)) ** 2
        color = color_for(error, truth)
        self.guesses.append(guess); self.truths.append(truth)
        self.errors.append(error); self.sles.append(sle); self.colors.append(color)
        if self.verbose:
            print(f"{_ANSI[color]}{i+1}: Guess ${guess:,.2f} Truth ${truth:,.2f} "
                  f"Error ${error:,.2f} SLE {sle:,.2f} | {item['title'][:40]}{_RESET}")

    def metrics(self) -> dict:
        n = len(self.errors)
        return {
            "model": self.title,
            "avg_error": sum(self.errors) / n,
            "rmsle": math.sqrt(sum(self.sles) / n),
            "hit_rate": 100 * sum(c == GREEN for c in self.colors) / n,
            "n": n,
        }

    def chart(self, title: str) -> None:
        """Trục log: sách $5 và sách $500 đều nhìn rõ, vài dự đoán vô lý ($9999) không làm bẹp cả biểu đồ."""
        import matplotlib.pyplot as plt
        lo = 0.5
        guesses = [max(g, lo) for g in self.guesses]          # log(0) không vẽ được
        top = max(max(self.truths), max(guesses)) * 1.5
        plt.figure(figsize=(9, 6))
        plt.plot([lo, top], [lo, top], color="deepskyblue", lw=2, alpha=0.6, label="dự đoán đúng")
        plt.scatter(self.truths, guesses, s=8, c=self.colors)
        plt.xscale("log"); plt.yscale("log")
        plt.xlabel("Giá thật ($, thang log)"); plt.ylabel("Giá dự đoán ($, thang log)")
        plt.xlim(lo, top); plt.ylim(lo, top); plt.title(title); plt.legend()
        plt.show()

    def run(self, chart: bool = True, results_file: str | None = None) -> dict:
        try:
            from tqdm.auto import tqdm
            it = tqdm(range(self.size), desc=self.title, disable=self.verbose)
        except ImportError:
            it = range(self.size)
        for i in it:
            self.run_datapoint(i)
        m = self.metrics()
        print(f"{m['model']}: Avg Error = ${m['avg_error']:,.2f} | RMSLE = {m['rmsle']:.2f} "
              f"| Hit rate = {m['hit_rate']:.1f}%")
        if chart:
            self.chart(f"{m['model']} | Err ${m['avg_error']:,.2f} | RMSLE {m['rmsle']:.2f} "
                       f"| Hits {m['hit_rate']:.1f}%")
        if results_file:
            save_result(m, results_file)
        return m


def save_result(metrics: dict, path: str) -> None:
    """Lưu kết quả vào 1 file JSON chung để notebook 06 vẽ biểu đồ so sánh."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    results = {}
    if os.path.exists(path):
        with open(path) as f:
            results = json.load(f)
    results[metrics["model"]] = metrics
    with open(path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
