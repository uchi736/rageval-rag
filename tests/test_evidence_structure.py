"""数値の表記ゆれ正規化と、文書ローカルな番号トークンの定義のテスト。"""

from __future__ import annotations

from rageval_rag.evidence import (
    LOCAL_NUMBER_TOKEN_RE,
    NUMERAL_CHARS,
    kanji_to_int,
    normalize_numbers,
)


# ---------- 数値の表記ゆれ正規化 ----------

def test_kanji_to_int_basic():
    assert kanji_to_int("五") == 5
    assert kanji_to_int("二十") == 20
    assert kanji_to_int("百一") == 101
    assert kanji_to_int("千二百三十四") == 1234
    assert kanji_to_int("二〇二六") == 2026   # 位取りなしの桁読み
    assert kanji_to_int("あ") is None


def test_normalize_numbers_kanji_years():
    """回帰: manual_v6_01 の「二十年未満のものは五年」↔「5年」。"""
    assert "20年" in normalize_numbers("二十年未満のものは五年")
    assert "5年" in normalize_numbers("二十年未満のものは五年")


def test_normalize_numbers_decimal_and_units():
    assert "1.3倍" in normalize_numbers("最高使用圧力の一・三倍の圧力")
    assert "0.2MPa" in normalize_numbers("〇・二メガパスカル")
    assert "0.1MPa" in normalize_numbers("0.1 MPa 以上")   # 空白除去


# ---------- 番号トークンの定義を1本にする (filter が別実装を持たない) ----------

def test_local_number_token_re_reads_kanji_after_normalization():
    """回帰: 漢数字の条番号が番号トークンとして拾えること。

    filter の誤結合検出はこの正規表現に依存している。独自の正規表現 +
    NFKC だけの正規化に戻ると、条番号が漢数字支配のコーパスで無反応になる。
    """
    text = normalize_numbers("ボイラー則第六十三条および様式第十一号、別表第七による")
    found = set(LOCAL_NUMBER_TOKEN_RE.findall(text))
    assert "第63条" in found
    assert "様式第11号" in found
    assert "別表第7" in found


def test_numeral_chars_covers_all_notations():
    """原文表記のまま拾う側 (chunker) が使う文字クラスに3表記が入っていること。"""
    import re
    rx = re.compile(f"[{NUMERAL_CHARS}]")
    for ch in ("1", "１", "六", "十", "百"):
        assert rx.match(ch), ch
