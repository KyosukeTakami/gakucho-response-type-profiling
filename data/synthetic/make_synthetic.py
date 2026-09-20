"""Generate a tiny SYNTHETIC micro-data CSV + answer key for tests.

Purely random data — no relation to any real student. Safe to commit and use in
CI (spec §9, §15). Deterministic via a fixed seed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def make(n_students: int = 200, seed: int = 20250723) -> None:
    rng = np.random.default_rng(seed)

    # One synthetic subject "国" with 3 items; type_ids 0(omit),1(correct),2,3,99.
    answer_key = []
    type_pool = [0, 1, 2, 3, 99]
    correct_of = {0: False, 1: True, 2: False, 3: False, 99: False}
    answer_type = {0: "無回答", 1: "１", 2: "２", 3: "３", 99: "上記以外の解答"}

    cols = {"実施年": ["2099"] * n_students,
            "地域規模": rng.integers(1, 4, n_students).astype(str),
            "性別": rng.integers(1, 3, n_students).astype(str)}

    for item in range(1, 4):
        probs = rng.dirichlet(np.array([0.5, 5.0, 1.0, 1.0, 0.5]))
        draws = rng.choice(type_pool, size=n_students, p=probs)
        rates = {t: round(100 * float((draws == t).mean()), 1) for t in type_pool}
        answer_key.append({
            "source": "SYNTHETIC", "subject": "Synthetic Language",
            "year": "2099", "question_number": f"{item}",
            "correct_condition": "", "correct_examples": [],
            "incorrect_examples": [],
            "answers": [{"type_id": t, "response_rate_percent": rates[t],
                         "correct": correct_of[t], "answer_type": answer_type[t]}
                        for t in type_pool],
        })
        cols[f"類型_国_{item:02d}"] = draws.astype(str)
        # 正誤 code: 0=omission,1=correct,2=incorrect
        seiggo = np.where(draws == 0, 0, np.where(draws == 1, 1, 2))
        cols[f"正誤_国_{item:02d}"] = seiggo.astype(str)

    df = pd.DataFrame(cols)
    df.to_csv(HERE / "synthetic_students.csv", index=False, encoding="cp932")
    (HERE / "synthetic_langkey.json").write_text(
        json.dumps(answer_key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote synthetic_students.csv ({df.shape}) and synthetic_langkey.json")


if __name__ == "__main__":
    make()
