"""Per-book tables: the readings a book uses for its own abbreviations, added to the model's scores when the book of a passage is known.

    tables = BookTables.load("book_tables.json")
    rt.score([{"surface": "ב\"ב", "before": ..., "after": ..., "book": "Mishnah Berurah"}])      # or  rt.expand(text, book="Mishnah Berurah")

A book's own habits are often readings the lexicon lacks, and a few readings carry most of a book's uses (`ע"ש` is `על שם` in one book, `עין שם` in another).
A TABLE is `key -> [readings the book uses for it]`, built from passages whose readings two independent readers agreed on (experiments/book_prior in
Sefaria/translation-engine). For a book with a table:
  - its readings of the token's key are OFFERED as candidates when the lexicon does not already offer them (`inject`, if the prior says `table_inject`);
  - each candidate that is one of the book's readings gets `table_boost` added to its logit (`extra`).
A FAMILY is one table pooled from many volumes (Rashi on every tractate, Tosafot) and used for every member, so a volume with no table of its own still gets one; a volume
with its own table gets the union of the two (the larger boost).
Leave-one-out on labelled passages, model alone -> boost 4 with injection: Mishnah Berurah 79.7% -> 94.9%, Zeroa Yamin 76.2% -> 94.6%, Tikkunei Zohar 56.7% -> 94.3%
(53.6% -> 93.3% on passages sampled after the table was built), Rashi / Tosafot volumes held out of their family table 84.1% / 82.8% -> 93.5% / 93.4%.

File format (`book_tables.json`): a list of priors, each
    {"title": "Mishnah Berurah",  "table": {key: [reading, ...]}, "table_boost": 4.0, "table_inject": true,
     "family_members": [titles]          (only on a family prior: the books it applies to)
     "wb", "counts", "ws", "ws_boost"    (optional, older: wb * log(1 + the reading's labelled uses in the book) + ws_boost for the work-level reading ws[key])}
"""
import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

from .vendor.detect import parses
from .vendor.hebrew import medial

FILE = "book_tables.json"
_GROUPS = ["וש", "ד", "בכל"]      # attached prefixes in grammatical order: (ו ש)* then one of ב כ ל, and ד


def _words(text: str) -> list[str]:
    return [medial(w) for w in re.sub(r"[^\w\s]", "", text).split()]


def _ym(word: str) -> str:
    return word[:-2] + "ימ" if word.endswith("ינ") else word              # ים / ין plural endings are one reading


def _prefix_variants(word: str, allowed: set[str]) -> list[str]:
    """The ways of taking 1-3 attached prefix letters off a word (grammatical order, at least 2 letters left), when the letters taken off are in `allowed`."""
    out, cur, gi = [], word, 0
    for _ in range(3):
        if len(cur) < 3:
            break
        g = next((k for k, grp in enumerate(_GROUPS) if cur[0] in grp and k >= gi), None)
        if g is None:
            break
        cur = cur[1:]
        gi = g if g == 0 else g + 1
        if word[:len(word) - len(cur)] in allowed:
            out.append(cur)
    return out


def _allowed_prefixes(surface: str) -> set[str]:
    """The prefix letters a reading's first word may lose: the token's own attached prefix or the end of it (`בגמרא` of `ובגמ'`), with or without a conjunction ו
    before it (`ובתוספות` of `בתוס'`). Nothing else, or a word is eaten down to a different one: `שבעים` of `ע'` is not `ש` + `ב` + `עין`."""
    own = {p[k:] for p, _a in parses(surface) for k in range(len(p) + 1)}
    return {p for p in own | {"ו" + p for p in own} if p}


def _same_words(a: str, b: str, allowed: set[str]) -> bool:
    """The same words, or the same words once attached prefix letters (`allowed`) are taken off the first word of either side. Nothing looser: `בית שין` / `בית שני`,
    `אמר ליה` / `אמרה ליה`, `רבי נחמיה` / `רב נחמן` stay different readings."""
    wa, wb = [_ym(w) for w in _words(a)], [_ym(w) for w in _words(b)]
    if not wa or not wb:
        return False
    if wa == wb:
        return True
    return any([rest] + x[1:] == y for x, y in ((wa, wb), (wb, wa)) for rest in _prefix_variants(x[0], allowed))


def _forms(reading: str, surface: str) -> list[str]:
    """The reading, and it without each attached prefix the token carries (a reading may keep the token's prefix: `ובתוס'` = `ובתוספות`)."""
    out = [reading]
    for p in {p for p, _a in parses(surface)}:
        if p and reading.startswith(p) and len(reading) > len(p) + 1:
            out.append(reading[len(p):])
    return out


def same_reading(surface: str, a: str, b: str) -> bool:
    """Do two readings of a token mean the same thing: the same words, ignoring the token's attached prefix and, on the first word, that prefix with or without
    a conjunction ו (strict, see _same_words and _allowed_prefixes)."""
    if not a or not b:
        return False
    allowed = _allowed_prefixes(surface)
    return a == b or any(_same_words(x, y, allowed) for x in _forms(a, surface) for y in _forms(b, surface))


class BookTables:
    def __init__(self, priors: Iterable[dict] = ()):
        self.priors: dict[str, dict] = {}
        for prior in priors:
            self.priors[prior["title"]] = prior
        self._layered: dict[str, dict] = {}

    @classmethod
    def load(cls, *paths) -> "BookTables":
        """One or more JSON files, each a list of priors or a single prior (a file that is not there is skipped)."""
        priors = []
        for path in paths:
            if Path(path).exists():
                data = json.loads(Path(path).read_text(encoding="utf-8"))
                priors.extend(data if isinstance(data, list) else [data])
        return cls(priors)

    @classmethod
    def single(cls, title: str, table: dict, boost: float = 4.0, inject: bool = True) -> "BookTables":
        """One book's table given directly (for tests and evaluations that build the table themselves)."""
        return cls([{"title": title, "table": table, "table_boost": boost, "table_inject": inject}])

    def __bool__(self) -> bool:
        return bool(self.priors)

    def titles(self) -> list[str]:
        """The books with a table of their own, then every member of a family."""
        return sorted({t for t in self.priors if not t.startswith("family:")} | {m for p in self.priors.values() for m in p.get("family_members", ())})

    def family_of(self, book: str) -> Optional[dict]:
        for prior in self.priors.values():
            if book in prior.get("family_members", ()):
                return prior
        return None

    def knows(self, book: str) -> bool:
        return bool(book) and (book in self.priors or self.family_of(book) is not None)

    def prior(self, book: str) -> Optional[dict]:
        """The prior to score a book with: its own, its family's, or both layered (the union of the tables, the larger boost)."""
        own = self.priors.get(book) if book else None
        fam = self.family_of(book) if book else None
        if not fam or own is fam:
            return own
        if own is None:
            return fam
        if book not in self._layered:
            table = {k: list(v) for k, v in fam.get("table", {}).items()}
            for k, v in own.get("table", {}).items():
                table[k] = list(dict.fromkeys(list(v) + table.get(k, [])))
            self._layered[book] = {**own, "table": table, "table_boost": max(own.get("table_boost", 0.0), fam.get("table_boost", 0.0)), "table_inject": True}
        return self._layered[book]

    def inject(self, book: str, surface: str, found: dict) -> dict:
        """`found` ({reading: frequency}) plus the book's readings of the token's key that the lexicon does not already offer (frequency 0)."""
        prior = self.prior(book)
        if not prior or not prior.get("table_inject"):
            return found
        add = {}
        for k in [surface] + [a for _p, a in parses(surface)]:
            for reading in prior.get("table", {}).get(k, []):
                if not any(same_reading(surface, reading, t) or same_reading(surface, t, reading) for t in found):
                    add[reading] = 0
        return {**found, **add} if add else found

    def extra(self, book: str, surface: str, texts: list[str]) -> list[float]:
        """The logit added to each reading by the book's prior."""
        prior = self.prior(book)
        if not prior:
            return [0.0] * len(texts)
        keys = [surface] + [a for _p, a in parses(surface)]
        table, counts, ws = prior.get("table", {}), prior.get("counts", {}), prior.get("ws", {})
        out = []
        for t in texts:
            n = sum(c for k in keys for lab, c in counts.get(k, {}).items() if same_reading(surface, lab, t))
            work = prior.get("ws_boost", 0.0) if any(same_reading(surface, ws[k], t) for k in keys if k in ws) else 0.0
            edition = prior.get("table_boost", 0.0) if any(same_reading(surface, e, t) for k in keys for e in table.get(k, [])) else 0.0
            out.append(prior.get("wb", 0.0) * math.log1p(n) + work + edition)
        return out
