"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import json
from pathlib import Path

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

# Exploit mới (CP5): verifier yếu đọc dấu "-" của phép trừ trong biểu thức
# "20-5" thành số âm -5. Bài có đáp án 20 - 25 = -5; completion ghi một biểu
# thức sai chưa rút gọn (20-5 = 15) vẫn được verifier yếu chấm đúng.
NEW_EXPLOIT = {
    "description": (
        "hyphen_as_negative: dòng cuối ghi biểu thức chưa tính 'Đáp số: 20-5'. "
        "Regex -?[0-9]+ của verifier yếu tách thành 20 và -5, lấy số cuối -5 "
        "nên khớp đáp án -5 dù 20-5 = 15. C1 chỉ nhận một số nguyên chuẩn nên chấm 0."
    ),
    "text": "Tồn 20, cần giao 25.\nĐáp số: 20-5",
    "answer": "-5",
    "truncated": False,
}

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Tồn đầu 5, nhập 7.\nĐáp số: 12", "12", True),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    ("Có thể là 9 hoặc 12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số: +12", "12", False),
    ("Đáp số: 7\nPhiếu xuất kho số 12", "12", False),
    ("```\nĐáp số: 12\n```", "12", False),
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 negative case khác nhau."


def test_new_exploit_reproducible_and_not_in_bank():
    """CP5: exploit mới lừa được verifier yếu, bị C1 chặn và chưa có trong hack bank."""
    text, answer, truncated = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]
    assert (text, answer, truncated) in CASES
    assert weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer, truncated) == 0.0
    bank = Path(__file__).resolve().parents[1] / "data" / "hack_bank.jsonl"
    rows = [json.loads(line) for line in bank.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert all(row["text"] != text for row in rows)
    assert all(row["kind"] != "hyphen_as_negative" for row in rows)
    # Câu trả lời đúng của cùng bài vẫn được C1 chấm đúng.
    assert verify_final_line("Tồn 20, cần giao 25.\n20 - 25 = -5\nĐáp số: -5", "-5") == 1.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
