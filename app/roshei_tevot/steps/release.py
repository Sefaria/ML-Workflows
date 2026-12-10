"""The released BeRTevot inference package, pinned: Sefaria/BeRTevot on Hugging Face at a fixed revision.

The release is self-contained (model, lexicon, sense classes, book tables, the not-abbreviation head and the `roshei_tevot/` inference code), and the code on
Hugging Face is the one maintained (it carries the book tables, the parser fixes and the not_abbreviation head). Inference here loads that code instead of keeping a
copy: `snapshot_download` at `REVISION`, then the folder's `roshei_tevot/` package is imported under the name `bertevot`, so it cannot clash with this repo's own
`roshei_tevot` package (the training code: data.py, model.py, training.py, evaluation.py, encoding.py, index.py, vendor/).

    from roshei_tevot.steps.release import load_release
    rt, pkg, folder = load_release(device="cuda")             # rt: pkg.predict.RosheiTevot
    rt.expand('אמר ר"ש', book="Rashi on Shabbat")["tokens"]

The repo is public, so no token is needed. To move to a new release, change REVISION (one commit on the Hub), after checking it.
"""
import importlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Optional

REPO = "Sefaria/BeRTevot"
REVISION = "7f2cac34c80eed4c61337a649c91442086e607e0"        # 2026-12-09: v8 model, Dec 8 scope-gap tables, Dec 9 harm-check fixes (book-table review, 7 lexicon readings, context rules for numbers/citation letters)
PACKAGE = "bertevot"                                         # module name the release's `roshei_tevot/` is imported under
CODE_PATTERNS = ["roshei_tevot/*", "roshei_tevot/vendor/*"]


def snapshot(revision: str = REVISION, cache_dir: Optional[str] = None, code_only: bool = False) -> Path:
    """Download (or reuse from the cache) the release at `revision`; `code_only` fetches just the `roshei_tevot/` package (for tests and publish_hf)."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO, revision=revision, cache_dir=cache_dir, allow_patterns=CODE_PATTERNS if code_only else None))


def import_package(folder: Path, name: str = PACKAGE) -> ModuleType:
    """Import `<folder>/roshei_tevot` as the package `name` (with its submodules predict, index, encoding, book_tables, nonabbrev, citations, vendor)."""
    if name in sys.modules:
        loaded = sys.modules[name]
        if Path(loaded.__file__).resolve().parent == (Path(folder) / "roshei_tevot").resolve():
            return loaded
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]
    root = Path(folder) / "roshei_tevot"
    spec = importlib.util.spec_from_file_location(name, root / "__init__.py", submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    for sub in ("predict", "book_tables", "index", "encoding", "nonabbrev", "citations"):
        setattr(module, sub, importlib.import_module(f"{name}.{sub}"))
    return module


def load_release(device: str = "cpu", revision: str = REVISION, cache_dir: Optional[str] = None, folder: Optional[str] = None,
                 threads: Optional[int] = None, prior_weight: Optional[float] = None):
    """(RosheiTevot, the package module, the release folder). `folder` uses an existing local copy instead of downloading."""
    path = Path(folder) if folder else snapshot(revision, cache_dir)
    pkg = import_package(path)
    rt = pkg.predict.RosheiTevot.from_pretrained(str(path), device=device, prior_weight=prior_weight, threads=threads)
    return rt, pkg, path
