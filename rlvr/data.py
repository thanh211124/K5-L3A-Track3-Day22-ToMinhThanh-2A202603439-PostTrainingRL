"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value != ""


# ---------------------------------------------------------------- fingerprint

def _tokenize(expr: str) -> list:
    """Tách expr thành token: ("num", int), ("op", c), ("(",), (")",).

    Dấu trừ đứng ở vị trí cần toán hạng và liền trước chữ số là dấu âm của literal.
    """
    tokens = []
    i, n = 0, len(expr)
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if expect_operand and ch == "-" and i + 1 < n and "0" <= expr[i + 1] <= "9":
            j = i + 1
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("num", int(expr[i:j])))
            i = j
            expect_operand = False
        elif "0" <= ch <= "9":
            j = i
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("num", int(expr[i:j])))
            i = j
            expect_operand = False
        elif ch in "+-*":
            tokens.append(("op", ch))
            i += 1
            expect_operand = True
        elif ch == "(":
            tokens.append(("(",))
            i += 1
            expect_operand = True
        elif ch == ")":
            tokens.append((")",))
            i += 1
            expect_operand = False
        else:
            raise ValueError(f"Ký tự không hợp lệ trong biểu thức: {ch!r}")
    return tokens


class _Parser:
    """Recursive descent: expr := term (('+'|'-') term)*, term := atom ('*' atom)*."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def advance(self):
        token = self.peek()
        if token is None:
            raise ValueError("Biểu thức kết thúc đột ngột.")
        self.pos += 1
        return token

    def parse(self):
        tree = self.expr()
        if self.peek() is not None:
            raise ValueError("Biểu thức thừa token.")
        return tree

    def expr(self):
        tree = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.advance()[1]
            tree = (op, tree, self.term())
        return tree

    def term(self):
        tree = self.atom()
        while self.peek() == ("op", "*"):
            self.advance()
            tree = ("*", tree, self.atom())
        return tree

    def atom(self):
        token = self.advance()
        if token[0] == "num":
            return token[1]
        if token[0] == "(":
            tree = self.expr()
            if self.advance() != (")",):
                raise ValueError("Thiếu ngoặc đóng.")
            return tree
        raise ValueError("Thiếu toán hạng.")


def _canonical(tree) -> str:
    if isinstance(tree, int):
        return str(tree)
    op, left, right = tree
    a, b = _canonical(left), _canonical(right)
    if op in ("+", "*") and b < a:
        a, b = b, a
    return f"({a}{op}{b})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = _tokenize(expr)
    if not tokens:
        raise ValueError("Biểu thức rỗng.")
    return _canonical(_Parser(tokens).parse())


# ---------------------------------------------------------------- splits

def _validate_row(row, heldout_families) -> str:
    """Kiểm một dòng và trả split đích."""
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    if not _is_nonempty_str(row.get("id")) or not _is_nonempty_str(row.get("family")):
        raise ValueError("id và family phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError("expr phải là str.")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
        raise ValueError("prompt phải là danh sách message.")
    split = row.get("split")
    if split not in SPLITS:
        raise ValueError(f"split không hợp lệ: {split!r}")
    if row["family"] in heldout_families:
        return "heldout"
    if split not in ("train_pool", "dev"):
        raise ValueError("Họ không thuộc held-out phải có split train_pool hoặc dev.")
    return split


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(heldout_families, str) or not all(isinstance(f, str) for f in heldout_families):
        raise ValueError("heldout_families phải là dãy tên họ.")
    heldout = set(heldout_families)

    entries = []
    for row in rows:
        target = _validate_row(row, heldout)
        fingerprint = expr_fingerprint(row["expr"])
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        entries.append((row["id"], _SPLIT_PRIORITY[target], canonical, target, fingerprint, row))
    entries.sort(key=lambda e: (e[0], e[1], e[2]))

    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    out = {name: [] for name in SPLITS}
    for row_id, _, _, target, fingerprint, row in entries:
        digest = prompt_hash(row["prompt"])
        if row_id in seen_ids or digest in seen_prompts or fingerprint in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(digest)
        seen_fps.add(fingerprint)
        out[target].append(row)
    return out


# ---------------------------------------------------------------- calibration

def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p):
        raise ValueError("p phải là số hữu hạn.")
    if not 0 <= p <= 1:
        raise ValueError("p phải nằm trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict:
    """Kiểm các dòng passrate, trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        row_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError("c phải là int trong [0, 8].")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("Trường n phải bằng 8.")
        if row_id in by_id:
            raise ValueError(f"ID trùng: {row_id}")
        by_id[row_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8 (int).")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)

    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, cần {n}.")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    positions = {family: 0 for family in queues}
    order = sorted(queues)
    selected = []
    while len(selected) < n:
        for family in order:
            if positions[family] < len(queues[family]):
                selected.append(queues[family][positions[family]])
                positions[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có phần tử lặp.")
    for row_id in ids:
        if not isinstance(row_id, str) or row_id not in by_id:
            raise ValueError(f"Thiếu ID: {row_id!r}")
    if not ids:
        return 0.0
    probs = [zero_std_prob(by_id[row_id]["c"] / 8, G) for row_id in ids]
    return sum(probs) / len(probs)
