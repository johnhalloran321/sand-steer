"""Repository hygiene scan (fails on any hit): data-like files, 16-hex tokens outside the allow-listed code pins,
personal / temporary absolute paths, e-mail addresses, key / token patterns."""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
GH = os.path.dirname(HERE)
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", ".venv"}
DATA_EXT = (".jsonl", ".npz", ".npy", ".pt", ".pth", ".bin", ".safetensors", ".parquet", ".csv", ".tsv", ".pkl",
            ".pickle", ".h5", ".arrow", ".gguf", ".json")
LOGOS = ("logo", "logo_dune", "logo_beach", "logo_castle", "logo_shells", "logo_beach_sand", "logo_castle_sand",
         "logo_shells_sand", "logo_dune_sand")
DEMO = ("qwen3-1.7b_realtime.mp4", "qwen3-1.7b_realtime.gif", "qwen3-1.7b_realtime_dark.gif", "qwen3-1.7b_teaser.gif",   # README demo recording
        "sand_banner_light.png", "sand_banner_dark.png",                                    # README banner
        "sand_overview_light.png", "sand_overview_dark.png")                                # README overview figure
ALLOWED_ASSETS = {f"assets/{n}.{e}" for n in LOGOS for e in ("png", "svg")} | {"assets/README.md"} | {
    "assets/demo/README.md", "assets/demo/sand_chat.gif"} | {f"assets/{n}" for n in DEMO}
ALLOWED_DATA = {"src/sand_steer/splits/gsm8k.json",   # the paper's GSM8K split: question ids + data sha1s, no text
                "src/sand_steer/_research/scripts/loopvec_08b/splits.json"}   # loopvec fit / val MATH-train ids + sha1s
BINARY_OK = (".png", ".svg", ".gif", ".mp4")
# Hex ids: any run of >= 12 hex characters (either case) delimited by non-alphanumerics ('_' and '.' count as
# delimiters, so ids inside file names are caught); all-digit runs are ignored only if shorter than 16 or a decimal
# fraction ("0.8966666666666666"). Allowed ONLY at these exact locations, each a public pin (dataset / repo commit,
# license-source sha, public model LFS blob prefix), a code pin of the research tree, or a test fixture literal.
HEX_ALLOW = {
    ("NOTICE", 12),  # 940d1bf8d976b7e2
    ("NOTICE", 33),  # d2527c3cdbaa60dd
    ("tests/research/qset_nudge/test_qset_mlx.py", 70),  # ef6728c402f2
    ("tests/research/sand_math500/test_smath_core.py", 47),  # c4101b1f51a2bb65
    ("tests/research/think_followups/test_pipeline.py", 61),  # 0123456789ab
    ("src/sand_steer/data.py", 11),  # 740312add88f7819
    ("src/sand_steer/data.py", 12),  # 6e4ed1a2a79af7d8
    ("src/sand_steer/data.py", 13),  # 21a5633873b6a120
    ("src/sand_steer/jlens.py", 14),  # d2527c3cdbaa60dd
    ("src/sand_steer/jlens.py", 16),  # 6fcc79011bd921ff
    ("src/sand_steer/_research/scripts/think/build_data.py", 5),  # 740312add88f7819
    ("src/sand_steer/_research/scripts/think/build_data.py", 7),  # 6e4ed1a2a79af7d8
    ("src/sand_steer/_research/scripts/think/build_data.py", 9),  # 21a5633873b6a120
    ("src/sand_steer/_research/scripts/sand_math500_models/smm_core.py", 84),  # 5989a0545651eeb6
    ("src/sand_steer/_research/scripts/sand_math500_models/smm_core.py", 87),  # 2a1a9e3f291c03e6
    ("src/sand_steer/_research/scripts/sand_math500_models/smm_core.py", 324),  # e2178d148179
    ("src/sand_steer/_research/scripts/sand_math500/hendrycks_math_equivalence.py", 2),  # 940d1bf8d976b7e2
    ("src/sand_steer/_research/scripts/sand_math500/hendrycks_math_equivalence.py", 3),  # c4101b1f51a2bb65
    ("src/sand_steer/_research/scripts/sand_math500/smath_core.py", 5),  # 1578e4c397f304ec
    ("src/sand_steer/_research/scripts/sand_math500/smath_core.py", 49),  # 6e4ed1a2a79af7d8
    ("src/sand_steer/_research/scripts/sand_math500/smath_core.py", 50),  # 21a5633873b6a120
    ("src/sand_steer/_research/scripts/sand_math500/smath_core.py", 53),  # 1aa0694a523af50f
    ("src/sand_steer/_research/scripts/sand_math500/smath_core.py", 54),  # 29576623da20af88
    ("src/sand_steer/_research/scripts/sand_math500/smath_core.py", 67),  # 1578e4c397f304ec
    ("src/sand_steer/_research/scripts/sand_math500/smath_core.py", 68),  # 01097bbfe26e0934
    ("src/sand_steer/_research/scripts/sand_models/sm_core.py", 260),  # 46179bc9809bd667
    ("src/sand_steer/_research/scripts/sand_models/sm_core.py", 277),  # fd7aefc719bf8995
    ("src/sand_steer/_research/scripts/sand_models/sm_core.py", 320),  # 14fb8e7f0a18d53d
    ("src/sand_steer/_research/scripts/sand_models/sm_core.py", 335),  # 7ab8fd8656312592
    # Qwen3.5-0.8B: public pins (upstream commit of weight-space-lp, Hub revisions of the base model and of the
    # released edit, the edit's sha256 values from its model card) and one research store key named in a comment
    ("src/sand_steer/_research/scripts/loopfix_08b/lf_wslp.py", 2),  # a7de510b204cf526
    ("src/sand_steer/_research/scripts/loopfix_08b/lf_astra.py", 6),  # 2fc06364715b967f
    ("src/sand_steer/_research/scripts/loopfix_08b/lf_astra.py", 31),  # d1671a178705bcab
    ("src/sand_steer/_research/scripts/loopfix_08b/lf_astra.py", 33),  # 2fc06364715b967f
    ("src/sand_steer/_research/scripts/loopfix_08b/lf_astra.py", 38),  # 82e2d733ea64feae
    ("src/sand_steer/_research/scripts/loopfix_08b/lf_astra.py", 39),  # 8ef3c61bc36af113
    ("src/sand_steer/_research/scripts/decode_speed/ds_speedups.py", 303),  # c93a89426d7a, 9290f4ba15af
    # the paper's GSM8K split (sand-test without sand-train): sha1 of the built train / test jsonl it indexes
    ("src/sand_steer/splits/gsm8k.json", 963),  # cc9d1679852634f3...
    ("src/sand_steer/splits/gsm8k.json", 964),  # 4a3eef48d6039e82...
    # loop-vector stage (sand-loopvec): research code pins (data sha1s, the pinned split's sha1s, the sha256 pins of the
    # math500_08b files, dart_budget's r6 code key) and the stack's registry pins (as in the paper tree's sm_core.py)
    ("src/sand_steer/_research/loopvec_stack/scripts/sand_models/sm_core.py", 261),  # 46179bc9809bd667
    ("src/sand_steer/_research/loopvec_stack/scripts/sand_models/sm_core.py", 280),  # fd7aefc719bf8995
    ("src/sand_steer/_research/loopvec_stack/scripts/sand_models/sm_core.py", 324),  # 14fb8e7f0a18d53d
    ("src/sand_steer/_research/loopvec_stack/scripts/sand_models/sm_core.py", 340),  # 7ab8fd8656312592
    ("src/sand_steer/_research/scripts/dart_budget/dart_budget.py", 64),  # 3b5287208a88fa09
    ("src/sand_steer/_research/scripts/loopvec_08b/splits.json", 3),  # 1aa0694a523af50f...
    ("src/sand_steer/_research/scripts/loopvec_08b/splits.json", 4),  # 29576623da20af88...
    ("src/sand_steer/_research/scripts/loopvec_08b/splits.json", 164),  # 0c3ebc19208fd56f...
    ("src/sand_steer/_research/scripts/loopvec_08b/splits.json", 231),  # 634e4e5bfe94c081...
    ("src/sand_steer/_research/scripts/m08_32k/m32_core.py", 56),  # 086e40da65f49459...
    ("src/sand_steer/_research/scripts/m08_32k/m32_core.py", 57),  # 4b8850371ddae542...
    ("src/sand_steer/_research/scripts/math500_08b/m08_core.py", 51),  # c2d80e31e25f7eb2...
    ("tests/research/loopvec_08b/test_lv_runkey.py", 2),  # e0a6bf316e20, 18450b9f8c92 (the research run's key parts)
    ("tests/research/loopvec_08b/test_lv_runkey.py", 17),  # e0a6bf316e20
    ("tests/research/loopvec_08b/test_lv_runkey.py", 18),  # 18450b9f8c92
    ("tests/research/loopvec_08b/test_lv_runkey.py", 19),  # 0905ca7fc323 (this package's dcode)
    ("tests/research/loopvec_08b/test_lv_runkey.py", 20),  # 795cd3f19fde (this package's gpu_check key)
}
HEX = re.compile(r"(?<![0-9A-Za-z])([0-9a-fA-F]{12,})(?![0-9A-Za-z])")


def hex_hits(line):
    for m in HEX.finditer(line):
        tok, st = m.group(1), m.start(1)
        if tok.isdigit() and (len(tok) < 16 or (st > 0 and line[st - 1] == ".")):
            continue
        yield tok


PATTERNS = {
    "personal path": re.compile(r"/Users/|/home/[a-z]|/private/(tmp|var)|JohnHalloran|claude-\d{3}|cc-socks"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}(?<!\.py)"),
    "hf token": re.compile(r"hf_[A-Za-z0-9]{30,}"),
    "api key": re.compile(r"(sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|xox[bap]-[A-Za-z0-9-]{10,})"),
    "key assignment": re.compile(r"(?i)(api_key|secret|password|token)\s*=\s*['\"][A-Za-z0-9_\-]{16,}['\"]"),
}
EMAIL_OK = {"halloj3@uw.edu"}         # the author's address (pyproject, NOTICE); nothing else


def _files():
    for root, dirs, files in os.walk(GH):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")
                   and not d.startswith(".backup_")]           # local edit backups (gitignored)
        for f in files:
            if ".pre_" in f:                                   # local edit backups (gitignored, not in the sdist)
                continue
            p = os.path.join(root, f)
            yield os.path.relpath(p, GH), p


def test_no_data_files():
    bad = [r for r, _ in _files() if r.endswith(DATA_EXT) and r not in ALLOWED_DATA]
    assert not bad, bad


def test_only_allow_listed_images_and_assets():
    imgs = [r for r, _ in _files() if r.endswith(BINARY_OK + (".jpg", ".jpeg", ".webp", ".ico", ".mov", ".webm"))]
    assert set(imgs) <= ALLOWED_ASSETS, sorted(set(imgs) - ALLOWED_ASSETS)
    other = [r for r, _ in _files() if r.startswith("assets/") and r not in ALLOWED_ASSETS]
    assert not other, other


def test_no_secrets_paths_emails_or_hex_lists():
    hits = []
    for rel, p in _files():
        if rel.endswith(BINARY_OK) or rel == "tests/test_scan.py":
            continue
        try:
            lines = open(p, encoding="utf-8").read().split("\n")
        except UnicodeDecodeError:
            hits.append((rel, 0, "binary file"))
            continue
        for i, line in enumerate(lines, 1):
            for name, rx in PATTERNS.items():
                for m in rx.finditer(line):
                    if name == "email" and m.group(0) in EMAIL_OK:
                        continue
                    hits.append((rel, i, name))
            if any(True for _ in hex_hits(line)) and (rel, i) not in HEX_ALLOW:
                hits.append((rel, i, "hex id"))
    assert not hits, hits[:50]


def test_hex_rule_catches_ids_and_ignores_decimals():
    assert list(hex_hits("x = 'deadbeefcafe0123'"))
    assert list(hex_hits("x = 'DEADBEEFCAFE0123'"))
    assert list(hex_hits("f = 'test_d_full_e2178d148179.jsonl'"))
    assert list(hex_hits("i = '1234567890123456'"))
    assert list(hex_hits("sha = '" + "a" * 40 + "'"))
    assert not list(hex_hits("acc = 0.8966666666666666"))
    assert not list(hex_hits("n = 123456789012"))
