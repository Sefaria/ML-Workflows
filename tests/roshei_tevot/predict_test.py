import os
import sys
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))

from roshei_tevot.publish_hf import build_senses  # noqa: E402
from roshei_tevot.steps.release import import_package, snapshot  # noqa: E402

# The inference code is the pinned release's (steps/release.py), so these tests run against it: only its roshei_tevot/ package is downloaded (no weights).
RELEASE_CODE = os.environ.get("RT_RELEASE_CODE")          # a local release folder instead of downloading the pinned code
PKG = import_package(Path(RELEASE_CODE) if RELEASE_CODE else snapshot(code_only=True))
add_markers = PKG.encoding.add_markers
ExpansionIndex, Lexicon = PKG.index.ExpansionIndex, PKG.index.Lexicon
RosheiTevot = PKG.predict.RosheiTevot


@pytest.fixture()
def tokenizer(tmp_path):
    chars = list("אבגדהוזחטיכלמנסעפצקרשתךםןףץ") + ['"', "'", "|", ".", ":", ","]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + chars + ["##" + c for c in chars]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizerFast(str(tmp_path / "vocab.txt"), do_lower_case=False)
    add_markers(tok)
    return tok


def make(tokenizer, senses=None, prior_weight=0.0):
    torch.manual_seed(0)
    model = BertModel(BertConfig(vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64), add_pooling_layer=False)
    lexicon = Lexicon(by_surface={'ר"ש': {"רבי יוסי": 30, "רבי יהודה": 10, "רבי יהודא": 5}}, by_bare={'ר"ש': {"רבי יוסי": 30, "רבי יהודה": 10, "רבי יהודא": 5}})
    expansions = list(lexicon.expansions())
    index = ExpansionIndex(lexicon, expansions, torch.nn.functional.normalize(torch.randn(len(expansions), 32), dim=-1))
    return RosheiTevot(model, tokenizer, {"logit_scale": 20.0, "pooling": "span"}, index, senses, prior_weight)


def test_find_detects_abbreviations_and_skips_letter_names(tokenizer):
    rt = make(tokenizer)
    _, tokens = rt.find('אמר ר"ש ומ"ם')
    surfaces = [t["surface"] for t in tokens]
    assert 'ר"ש' in surfaces
    assert 'מ"ם' not in surfaces                                  # a letter name, never an abbreviation


def test_token_offsets_point_at_the_surface(tokenizer):
    rt = make(tokenizer)
    text, tokens = rt.find('אמר ר"ש')
    for t in tokens:
        assert text[t["start"]:t["end"]] == t["surface"]


def test_scores_are_probabilities_over_the_readings_and_sorted(tokenizer):
    rt = make(tokenizer, prior_weight=0.5)
    out = rt.expand('אמר ר"ש אבגד')
    token = next(t for t in out["tokens"] if t["surface"] == 'ר"ש')
    assert token["n_readings"] == 4                        # the three lexicon readings and the citation reading `רמז ש'`
    assert sum(g["probability"] for g in token["senses"]) == pytest.approx(1.0, abs=1e-4)
    probs = [g["probability"] for g in token["senses"]]
    assert probs == sorted(probs, reverse=True)


def test_readings_of_one_sense_are_one_answer(tokenizer):
    senses = {'ר"ש': {"0": {"label": "Rabbi Yehuda", "texts": ["רבי יהודה", "רבי יהודא"], "expansions": ["רבי יהודה", "רבי יהודא"]},
                      "1": {"label": "Rabbi Yose", "texts": ["רבי יוסי"], "expansions": ["רבי יוסי"]}}}
    rt = make(tokenizer, senses)
    token = next(t for t in rt.expand('אמר ר"ש')["tokens"] if t["surface"] == 'ר"ש')
    assert len(token["senses"]) == 3                       # Rabbi Yose, Rabbi Yehuda (two spellings, one answer) and the citation reading `רמז ש'`
    yehuda = next(g for g in token["senses"] if g["sense"] == 0)
    assert yehuda["label"] == "Rabbi Yehuda" and {r["text"] for r in yehuda["readings"]} == {"רבי יהודה", "רבי יהודא"}


def test_the_frequency_prior_moves_probability_to_the_frequent_reading(tokenizer):
    flat = make(tokenizer, prior_weight=0.0).score([{"surface": 'ר"ש', "before": "א", "after": "ב"}])[0]
    prior = make(tokenizer, prior_weight=3.0).score([{"surface": 'ר"ש', "before": "א", "after": "ב"}])[0]
    share = lambda r: next(g["probability"] for g in r["senses"] if g["text"] == "רבי יוסי")       # noqa: E731  (freq 30, the most frequent)
    assert share(prior) > share(flat)


def test_a_bare_numeral_gets_no_citation_readings(tokenizer):
    rt = make(tokenizer)
    assert 'סק"ג' not in rt.candidates('קי"ב') and all(not t.startswith("קיצור") for t in rt.candidates('קי"ב'))
    assert rt.candidates("סי'") == {} or all("י'" not in t for t in rt.candidates("סי'"))      # a truncated word is not unit + numeral


def test_a_token_with_nothing_to_offer_has_no_senses(tokenizer):
    rt = make(tokenizer)
    assert rt.score([{"surface": 'בלה"בלה', "before": "א", "after": "ב"}])[0] == {"senses": [], "n_readings": 0}


def test_build_senses_collects_classes_from_train_rows():
    rows = ['{"key": "ר\\"ש", "candidates": ["רבי יוסי", "רבי יהודה"], "candidate_senses": [1, 0], "sense": 0, "sense_label": "Rabbi Yehuda", "sense_texts": ["רבי יהודה"]}',
            '{"key": "ר\\"ש", "candidates": ["רבי יוסי"], "candidate_senses": [1], "sense": null}', '{"candidates": []}']
    senses = build_senses(rows)
    assert senses['ר"ש']["0"] == {"label": "Rabbi Yehuda", "texts": ["רבי יהודה"], "expansions": ["רבי יהודה"]}
    assert senses['ר"ש']["1"]["expansions"] == ["רבי יוסי"]


def test_collect_tables_gathers_train_counts_per_key():
    from roshei_tevot.publish_hf import collect_tables
    rows = ['{"key": "ר\\"ש", "candidates": ["רבי יוסי", "רבי יהודה"], "candidate_train_counts": [30, 0]}',
            '{"key": "ר\\"ש", "candidates": ["רבי יוסי", "רבי יהודה"], "candidate_train_counts": [30, 4]}', '{"key": "א\\"ב", "candidates": ["אב"], "candidate_train_counts": [0]}']
    _, counts = collect_tables(rows)
    assert counts == {'ר"ש': {"רבי יוסי": 30, "רבי יהודה": 4}}              # a key with no training example has no table


def test_train_count_finds_the_key_through_a_prefix_and_strips_the_prefix_from_the_reading(tokenizer):
    rt = make(tokenizer)
    rt.train_counts = {'ר"ש': {"רבי יוסי": 30}}
    assert rt.train_count('ר"ש', "רבי יוסי") == 30
    assert rt.train_count('ור"ש', "ורבי יוסי") == 30                       # the prefix ו attached to both
    assert rt.train_count('ר"ש', "רבי יהודה") == 0


def test_train_counts_switch_the_default_prior_on_and_a_reading_never_seen_in_training_loses(tokenizer):
    plain = make(tokenizer)
    assert plain.prior_weight == 0.0                                       # no counts: the model alone
    counted = make(tokenizer)
    counted.train_counts = {'ר"ש': {"רבי יוסי": 1000}}
    counted.prior_weight = 0.5
    row = [{"surface": 'ר"ש', "before": "א", "after": "ב"}]
    share = lambda r: next(g["probability"] for g in r["senses"] if g["text"] == "רבי יוסי")       # noqa: E731
    assert share(counted.score(row)[0]) > share(plain.score(row)[0])


# ---- per-book tables -------------------------------------------------------------------------------------------------------------

BookTables, same_reading = PKG.book_tables.BookTables, PKG.book_tables.same_reading


def test_same_reading_is_strict_about_words_and_lenient_about_prefixes():
    assert same_reading('בתוס\'', "ובתוספות", "תוספות") is True           # the token's own prefix and a prefix letter are not a different reading
    assert same_reading('ב"ש', "בית שין", "בית שני") is False             # one letter apart is a different reading
    assert same_reading('ר"ש', "אמר רבי", "אמר רב") is False


def test_a_books_table_adds_its_readings_as_candidates_and_boosts_them(tokenizer):
    rt = make(tokenizer)
    tables = BookTables.single("Some Book", {'ר"ש': ["רבי שמעון"]}, boost=100.0)
    row = {"surface": 'ר"ש', "before": "אמר", "after": "אבגד"}
    plain = rt.score([row], book_tables=tables)[0]
    booked = rt.score([{**row, "book": "Some Book"}], book_tables=tables)[0]
    other = rt.score([{**row, "book": "Other Book"}], book_tables=tables)[0]
    assert booked["n_readings"] == plain["n_readings"] + 1 == other["n_readings"] + 1      # the table's reading is offered only for its book
    assert booked["senses"][0]["text"] == "רבי שמעון"
    assert booked["senses"][0]["probability"] > 0.99


def test_expand_takes_a_book_and_nothing_changes_without_a_table(tokenizer):
    rt = make(tokenizer)
    rt.book_tables = BookTables.single("Some Book", {'ר"ש': ["רבי שמעון"]}, boost=100.0)
    with_book = next(t for t in rt.expand('אמר ר"ש אבגד', book="Some Book")["tokens"] if t["surface"] == 'ר"ש')
    without = next(t for t in rt.expand('אמר ר"ש אבגד')["tokens"] if t["surface"] == 'ר"ש')
    assert with_book["senses"][0]["text"] == "רבי שמעון"
    assert without["n_readings"] == 4


def test_a_family_table_serves_every_member_and_layers_under_a_volumes_own():
    family = {"title": "family:F", "family_members": ["F on A", "F on B"], "table": {'ר"ש': ["רבי שמעון"], 'ע"ש': ["על שם"]}, "table_boost": 4.0, "table_inject": True}
    own = {"title": "F on B", "table": {'ע"ש': ["עין שם"]}, "table_boost": 2.0, "table_inject": True}
    tables = BookTables([family, own])
    assert tables.knows("F on A") and tables.knows("F on B") and not tables.knows("G")
    assert tables.prior("F on A") is family
    layered = tables.prior("F on B")
    assert layered["table"]['ע"ש'] == ["עין שם", "על שם"] and layered["table"]['ר"ש'] == ["רבי שמעון"]      # its own reading first
    assert layered["table_boost"] == 4.0


def test_book_tables_load_from_a_file(tmp_path):
    (tmp_path / "book_tables.json").write_text('[{"title": "Some Book", "table": {"ר\\"ש": ["רבי שמעון"]}, "table_boost": 4.0, "table_inject": true}]', encoding="utf-8")
    tables = BookTables.load(tmp_path / "book_tables.json", tmp_path / "missing.json")
    assert tables.knows("Some Book")
    assert tables.extra("Some Book", 'ר"ש', ["רבי שמעון", "רבי יוסי"]) == [4.0, 0.0]


def test_sense_additions_join_existing_classes_and_make_new_ones_and_are_idempotent():
    from roshei_tevot.publish_hf import merge_sense_additions

    senses = {'ב"י': {"0": {"label": "x", "texts": ["בית יוסף"], "expansions": ["בית יוסף"]}}}
    additions = {'ב"י': {"0": {"label": "", "expansions": ["בית יוסף", "בית יוסף הקדוש"]}, "1": {"label": "", "expansions": ["בית ישראל", "בית  ישראל"]}},
                 'ד"ס': {"0": {"label": "", "expansions": ["דף ס", "דף ס'"]}}}
    once = merge_sense_additions(senses, additions)
    assert once['ב"י']["0"]["expansions"] == ["בית יוסף", "בית יוסף הקדוש"] and once['ב"י']["0"]["label"] == "x"
    assert once['ב"י']["1"]["expansions"] == ["בית  ישראל", "בית ישראל"] and once['ד"ס']["0"]["expansions"] == ["דף ס", "דף ס'"]
    import copy

    assert merge_sense_additions(copy.deepcopy(once), additions) == once


def test_merged_spelling_variants_are_one_answer(tokenizer):
    senses = {'ר"ש': {"0": {"label": "", "texts": [], "expansions": ["רבי יהודה", "רבי יהודא"]}}}
    rt = make(tokenizer, senses=senses)
    out = rt.score([{"surface": 'ר"ש', "before": "אמר", "after": "אבגד"}])[0]
    top = out["senses"][0] if out["senses"][0]["sense"] is not None else next(g for g in out["senses"] if g["sense"] is not None)
    assert {r["text"] for r in top["readings"]} == {"רבי יהודה", "רבי יהודא"}


def test_the_tokenizer_is_read_from_tokenizer_json_so_its_pre_tokenizer_is_kept(tmp_path):
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    load_tokenizer = PKG.encoding.load_tokenizer

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "[MASK]": 4, 'ר"ש': 5, "אמר": 6}
    tk = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(r"[א-ת]+(?:[\"'][א-ת]+)?"), behavior="removed", invert=True)      # keeps `ר"ש` whole, like BEREL's
    tk.save(str(tmp_path / "tokenizer.json"))
    tok = load_tokenizer(str(tmp_path))
    assert tok.tokenize('אמר ר"ש') == ["אמר", 'ר"ש']                  # a generic BertTokenizer built from the vocabulary would split the abbreviation
    assert "<abbr>" in tok.get_vocab() and "</abbr>" in tok.get_vocab()


def test_a_context_scored_again_is_not_encoded_again(tokenizer):
    rt = make(tokenizer)
    calls = []
    original = rt._encode_batch
    rt._encode_batch = lambda rows: (calls.append(len(rows)), original(rows))[1]
    row = {"surface": 'ר"ש', "before": "אמר", "after": "אבגד"}
    first = rt.score([row, {**row, "before": "אמרו"}])
    again = rt.score([row, {**row, "book": "Some Book"}])
    assert calls == [2]                                              # both contexts encoded once, the repeats came from the cache
    assert first[0]["senses"][0]["text"] == again[0]["senses"][0]["text"]


# ---- sense grouping, citation readings, cosines --------------------------------------------------------------------------------------

def describe(rt, surface, probs):
    return rt._describe(surface, probs, {t: 0 for t in probs})


def test_a_reading_is_looked_up_without_the_prefix_the_token_carries(tokenizer):
    rt = make(tokenizer, senses={"גמ'": {"0": {"label": "Gemara", "texts": ["גמרא"], "expansions": ["גמרא"]}, "1": {"label": "finished", "texts": [], "expansions": ["גמר"]}}})
    assert rt.sense_for("ובגמ'", "ובגמרא") == ("גמ'", 0)
    groups = describe(rt, "ובגמ'", {"ובגמרא": 0.80, "גמרא": 0.18, "בגמרא": 0.01, "גמר": 0.01})
    assert [g["label"] for g in groups] == ["Gemara", "finished"]                       # was ובגמרא 0.80 / גמרא 0.18 / בגמרא 0.01, three answers
    assert groups[0]["probability"] == pytest.approx(0.99) and groups[0]["text"] == "ובגמרא"
    assert [r["text"] for r in groups[0]["readings"]] == ["ובגמרא", "גמרא", "בגמרא"]


def test_bare_keys_come_before_a_prefixed_key_with_classes_of_its_own(tokenizer):
    senses = {'כ"כ': {"0": {"label": "so wrote", "texts": [], "expansions": ["כן כתב"]}, "1": {"label": "so much", "texts": [], "expansions": ["כל כך"]}},
              'וכ"כ': {"4": {"label": "", "texts": [], "expansions": ["וכן כתב"]}}}
    rt = make(tokenizer, senses=senses)
    groups = describe(rt, 'וכ"כ', {"וכן כתב": 0.6, "כן כתב": 0.3, "וכל כך": 0.1})
    assert [(g["key"], g["sense"], round(g["probability"], 6)) for g in groups] == [('כ"כ', 0, 0.9), ('כ"כ', 1, 0.1)]


def test_a_class_under_a_longer_key_joins_the_same_reading_under_a_shorter_one(tokenizer):
    senses = {'רא"ש': {"0": {"label": "", "texts": [], "expansions": ["רבינו אשר"]}},
              'הרא"ש': {"0": {"label": "the Rosh", "texts": [], "expansions": ["רבי אשר בן יחיאל", "רבינו אשר"]}}}
    rt = make(tokenizer, senses=senses)
    groups = describe(rt, 'והרא"ש', {"רבי אשר בן יחיאל": 0.68, "רבינו אשר": 0.32})
    assert len(groups) == 1 and groups[0]["label"] == "the Rosh" and groups[0]["probability"] == pytest.approx(1.0)


def test_a_reading_no_class_lists_joins_the_answer_it_equals_without_the_prefix_but_never_bridges_two_classes(tokenizer):
    senses = {'מש"כ': {"0": {"label": "what he wrote", "texts": [], "expansions": ["מה שכתב"]}}}
    rt = make(tokenizer, senses=senses)
    groups = describe(rt, 'מש"כ', {"ממה שכתב": 0.5, "מה שכתב": 0.45, "משכב": 0.05})
    assert [round(g["probability"], 6) for g in groups] == [0.95, 0.05] and groups[0]["label"] == "what he wrote" and groups[0]["text"] == "ממה שכתב"
    two = {'גמ\'': {"0": {"label": "a", "texts": [], "expansions": ["גמרא"]}}, 'בגמ\'': {"0": {"label": "b", "texts": [], "expansions": ["בגמר"]}}}
    rt = make(tokenizer, senses=two)
    assert len(describe(rt, "בגמ'", {"גמרא": 0.4, "בגמר": 0.4, "ובגמרא": 0.2})) >= 2


def test_geresh_marks_do_not_make_two_answers(tokenizer):
    rt = make(tokenizer, senses={'ה"ד': {"0": {"label": "halakha 4", "texts": [], "expansions": ["הלכה ד"]}}})
    assert len(describe(rt, 'ה"ד', {"הלכה ד": 0.6, "הלכה ד'": 0.3, "הלכה ד׳": 0.1})) == 1
    groups = describe(rt, 'בסק"ג', {"בסעיף קטן ג'": 0.5, "סעיף קטן ג׳": 0.3, "סעיף קטן ג": 0.1, "בסוף קטע ג": 0.1})     # no class lists them
    assert [round(g["probability"], 6) for g in groups] == [0.9, 0.1]
    assert groups[0]["text"] == "בסעיף קטן ג'" and len(groups[0]["readings"]) == 3


def test_number_readings_are_one_answer_by_value(tokenizer):
    senses = {"ד'": {"0": {"label": "page / folio", "texts": ["דף"], "expansions": ["דף"]}, "5": {"label": "", "texts": [], "expansions": ["NUMBER:4", "ארבעת"]}}}
    rt = make(tokenizer, senses=senses)
    groups = describe(rt, "ד'", {"ארבעה": 0.6, "ארבע": 0.2, "ארבעת": 0.05, "דף": 0.15})
    number = groups[0]
    assert number["kind"] == "number" and number["label"] == "the number 4" and number["probability"] == pytest.approx(0.85)
    assert [r["text"] for r in number["readings"]] == ["ארבעה", "ארבע", "ארבעת"]
    assert groups[1]["label"] == "page / folio"
    prefixed = describe(rt, "כד'", {"כארבעה": 0.5, "ארבעה": 0.3, "כדי": 0.2})            # behind a prefix too
    assert prefixed[0]["label"] == "the number 4" and prefixed[0]["probability"] == pytest.approx(0.8)
    assert describe(rt, 'ר"ש', {"ארבעה": 0.5, "רבי שמעון": 0.5})[0].get("kind") is None    # a number word is a number only when the token spells it


def test_grouping_stays_strict_about_different_words(tokenizer):
    rt = make(tokenizer)
    rabbi = describe(rt, "ור'", {"ורבי": 0.5, "רבי": 0.3, "ורב": 0.2})
    assert sorted(len(g["readings"]) for g in rabbi) == [1, 2] and {r["text"] for r in rabbi[0]["readings"]} == {"ורבי", "רבי"}
    names = describe(rt, 'ור"א', {"ורבי אליעזר": 0.4, "רבי אליעזר": 0.2, "רבי אלעזר": 0.4})
    assert sorted(len(g["readings"]) for g in names) == [1, 2]
    assert len(describe(rt, 'בר"ש', {"בר שמעון": 0.5, "רבי שמעון": 0.5})) == 2          # the ב of בר is not the token's prefix: one letter would be left


def test_citation_readings_are_offered_beside_the_lexicons_own(tokenizer):
    rt = make(tokenizer)
    found = rt.candidates('ר"ש')
    assert {"רבי יוסי", "רבי יהודה", "רבי יהודא"} <= set(found) and any(t.startswith("רמז") for t in found)


def test_score_returns_the_raw_cosine_of_every_reading_and_the_tokens_top_cosine(tokenizer):
    rt = make(tokenizer, prior_weight=0.0)
    out = rt.score([{"surface": 'ר"ש', "before": "אמר", "after": "אבגד"}])[0]
    readings = [r for g in out["senses"] for r in g["readings"]]
    assert all(-1.0 <= r["cosine"] <= 1.0 for r in readings)
    assert out["top_cosine"] == max(r["cosine"] for r in readings)
    by_p = [r["text"] for r in sorted(readings, key=lambda r: -r["probability"])]
    assert by_p == [r["text"] for r in sorted(readings, key=lambda r: -r["cosine"])]      # with no prior the softmax keeps the cosine order
    token = next(t for t in rt.expand('אמר ר"ש אבגד')["tokens"] if t["surface"] == 'ר"ש')
    assert "top_cosine" in token and all("cosine" in r for g in token["senses"] for r in g["readings"])
    assert rt.score([{"surface": 'בלה"בלה', "before": "א", "after": "ב"}])[0] == {"senses": [], "n_readings": 0}


def test_same_reading_does_not_eat_a_word_down_to_another():
    assert same_reading("ע'", "שבעים", "עין") is False                     # not ש + ב + עין (ים / ין are one ending)
    assert same_reading('ע"ש', "שבעים", "עין") is False
    assert same_reading("בגמ'", "בגמרא", "גמרא") is True                    # the token's own prefix
    assert same_reading("ובגמ'", "ובגמרא", "גמרא") is True
    assert same_reading('כמ"ש', "וכמו שכתב", "כמו שכתב") is True            # a conjunction ו on the first word
    assert same_reading('ת"ח', "תלמידי חכמים", "תלמידי חכמין") is True


def test_inject_still_skips_readings_the_lexicon_already_offers():
    tables = BookTables.single("B", {"גמ'": ["גמרא"], "ע'": ["עין"]})
    assert tables.inject("B", "בגמ'", {"בגמרא": 5}) == {"בגמרא": 5}        # the same reading with the token's prefix
    assert tables.inject("B", "ע'", {"שבעים": 3}) == {"שבעים": 3, "עין": 0}   # a different word: offered
    assert tables.extra("B", "ע'", ["שבעים", "עין"]) == [0.0, 4.0]


# ---- against a real release (735 MB): RT_RELEASE=/path/to/release python -m pytest tests/roshei_tevot/predict_test.py -k release ----------

RELEASE = os.environ.get("RT_RELEASE")


@pytest.fixture(scope="module")
def release():
    return RosheiTevot.from_pretrained(RELEASE, device="cpu", threads=4)


@pytest.mark.skipif(not RELEASE, reason="set RT_RELEASE to a release folder (Sefaria/BeRTevot) to run")
@pytest.mark.parametrize("text, surface, book, label", [
    ('ועיין במשנה ברורה סימן תרנ"ו בסק"ג שכתב דאם אין לו אלא לחם אחד מברך עליו', 'בסק"ג', None, None),
    ("ובגמ' אמרו שאין מערבין שמחה בשמחה ולכן אין נושאין נשים במועד", "ובגמ'", None, "Gemara"),
    ('והרמב"ם פסק כן בפרק ג\' מהלכות שבת, וכ"כ הטור והשלחן ערוך בשם הגאונים', 'וכ"כ', "Mishnah Berurah", "so wrote"),
    ('ומה שהקשה על דברי רש"י כבר תירצו התוספות בדבור המתחיל אמר רבא, וע"ש היטב', 'וע"ש', "Mishnah Berurah", "see there"),
    ("ונותנין לו ד' כוסות של יין", "ד'", None, "the number 4"),
])
def test_release_spellings_of_one_answer_are_one_class(release, text, surface, book, label):
    token = next(t for t in release.expand(text, book=book)["tokens"] if t["surface"] == surface)
    top = token["senses"][0]
    assert top["probability"] > 0.95 and len(top["readings"]) >= 2          # was split, e.g. ובגמרא 0.81 / גמרא 0.18
    assert label is None or top["label"] == label
    assert 0 < token["top_cosine"] <= 1
