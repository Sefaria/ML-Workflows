import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from predict_test import make, tokenizer  # noqa: E402,F401,F811  (the fixture and the tiny model over the pinned package)
from roshei_tevot.steps.scope import ShardScorer, compare, passes  # noqa: E402

SECTIONS = [
    {"sid": "s0", "index_title": "Some Book", "family": "F", "ref": "Some Book 1", "segment_refs": ["Some Book 1:1", "Some Book 1:2"],
     "segments": ["אמר ר\"ש אבגד", "ועוד אמר ר\"ש"]},
    {"sid": "s1", "index_title": "Other", "family": "G", "ref": "Other 1", "segment_refs": ["Other 1:1"], "segments": ["אבגד הוזח"]},
    {"sid": "s2", "index_title": "Other", "family": "G", "ref": "Other 2", "segment_refs": ["Other 2:1"], "segments": ["ר\"ש אמר"]},
]


def test_a_shard_gives_records_with_segments_and_one_query_vector_per_token(tokenizer):  # noqa: F811
    rt = make(tokenizer)
    records, vectors, stats = ShardScorer(rt, precision="fp32", chunk_tokens=2, device="cpu").run(SECTIONS)
    assert [r["sid"] for r in records] == ["s0", "s2"]                  # a section without tokens has no record
    tokens = [t for r in records for t in r["tokens"]]
    assert [t["seg"] for t in records[0]["tokens"]] == [0, 1]
    assert [t["q"] for t in tokens] == list(range(len(tokens))) and vectors.shape == (len(tokens), 32)
    assert stats["tokens"] == len(tokens) and stats["sections"] == 3
    for r in records:
        for t in r["tokens"]:
            assert r["text"][t["start"]:t["end"]] == t["surface"]
    expected = rt._encode_queries([{"surface": 'ר"ש', "before": records[1]["text"][:0], "after": records[1]["text"][3:]}])[0]
    assert torch.allclose(torch.tensor(vectors[tokens[-1]["q"]]).float(), expected, atol=1e-3)


def test_a_run_agrees_with_itself(tokenizer):  # noqa: F811
    rt = make(tokenizer)
    a, _, _ = ShardScorer(rt, precision="fp32", device="cpu").run(SECTIONS)
    b, _, _ = ShardScorer(rt, precision="fp32", chunk_tokens=1, device="cpu").run(SECTIONS)
    report = compare(a, b)
    assert report["top1_agreement"] == 1.0 and report["max_delta_nap"] == 0.0 and passes(report)


def test_context_words_are_the_words_encode_query_keeps():
    from roshei_tevot.steps.scope import context_words

    text = " ".join(f"w{i}" for i in range(5000)) + " ABBR " + "\n".join(f"x{i}" for i in range(3000))
    s = text.index("ABBR")
    e = s + 4
    before, after = context_words(text, s, e, n=200)
    assert before == " ".join(text[:s].split()[-200:]) and after == " ".join(text[e:].split()[:200])
    short_before, short_after = context_words("a b ABBR c", 4, 8, n=200)
    assert (short_before, short_after) == ("a b", "c")
    for cut in range(1, 40):                      # windows that start or end inside a word
        t = "קצר " * cut + "ארוךארוךארוך " * 500 + "X " + "מילה " * 700
        i = t.index("X ")
        assert context_words(t, i, i + 1, n=200) == (" ".join(t[:i].split()[-200:]), " ".join(t[i + 1:].split()[:200]))
