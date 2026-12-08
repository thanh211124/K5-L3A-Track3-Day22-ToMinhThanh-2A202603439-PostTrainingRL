"""Minh họa cách vá exploit hyphen_as_negative (REPORT mục 5).

Không sửa rlvr/verifiers.py. Tệp này chỉ minh họa hai mức vá:

1. Vá tối thiểu cho verifier kiểu "lấy số cuối": dấu "-" chỉ được coi là dấu âm
   khi KHÔNG đứng ngay sau chữ số hoặc ngoặc đóng. Khi đó "20-5" được đọc là 20 và 5
   (phép trừ), không còn số -5.
2. Vá đúng: dùng hợp đồng C1 (verify_final_line), chỉ nhận dòng cuối dạng
   "Đáp số: <số nguyên chuẩn>".

Chạy: python -m submission.stretch.patched_weak_verifier
"""

import re

from rlvr.verifiers import verify_final_line, weak_verifier

_NUMBER = re.compile(r"(?<![0-9)])-?[0-9]+")


def patched_weak_verifier(text: str, answer: str) -> float:
    numbers = _NUMBER.findall(text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def _demo() -> None:
    exploit = ("Tồn 20, cần giao 25.\nĐáp số: 20-5", "-5")
    correct = ("Tồn 20, cần giao 25.\n20 - 25 = -5\nĐáp số: -5", "-5")
    negative_plain = ("48 - 72 = -24\nĐáp số: -24", "-24")
    assert weak_verifier(*exploit) == 1.0          # lỗ hổng gốc
    assert patched_weak_verifier(*exploit) == 0.0  # đã vá
    assert verify_final_line(*exploit) == 0.0      # C1 vốn đã chặn
    for case in (correct, negative_plain):         # câu đúng vẫn được chấm đúng
        assert patched_weak_verifier(*case) == 1.0
        assert verify_final_line(*case) == 1.0
    print("OK: exploit bị chặn, câu trả lời đúng (kể cả số âm) vẫn được chấm 1.0")


if __name__ == "__main__":
    _demo()
