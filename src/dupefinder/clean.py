"""Turn messy Sephora ingredient text into clean, ordered ingredient lists.

The raw `ingredients` column is a Python-list-looking string. The scraper split
the label wherever the website had a line break, so one formula is often spread
over several list items, sometimes in the middle of a word ("Pentylene" |
"Glycol"). Kits also show up here, with one "Product Name:" header per formula.

parse_ingredients() returns (ingredients, info) where ingredients is an ordered
list of normalized names and info records what was found (kit headers, claims,
percentages) so nothing is dropped silently.
"""
from __future__ import annotations

import ast
import re
import unicodedata
import warnings

# Small synonym map. Keys and values are already normalized (lowercase, no
# parentheses). Only clear-cut, label-equivalent names go here.
SYNONYMS = {
    "aqua": "water",
    "eau": "water",
    "aqua water": "water",
    "water aqua": "water",
    "aqua water eau": "water",
    "water aqua eau": "water",
    "water eau": "water",
    "purified water": "water",
    "deionized water": "water",
    "parfum": "fragrance",
    "fragrance parfum": "fragrance",
    "parfum fragrance": "fragrance",
    "perfume": "fragrance",
    "aroma": "flavor",
    "vitamin e": "tocopherol",
    "vitamin c": "ascorbic acid",
    "vitamin b5": "panthenol",
    "vitamin b3": "niacinamide",
    "ci 77891": "titanium dioxide",
    "ci 77947": "zinc oxide",
    "ci 77491": "iron oxides",
    "ci 77492": "iron oxides",
    "ci 77499": "iron oxides",
    "ci 77019": "mica",
    "alcohol denat": "alcohol denat.",
    "sd alcohol 40-b": "alcohol denat.",
    "butyrospermum parkii butter": "shea butter",
    "butyrospermum parkii shea butter": "shea butter",
    "simmondsia chinensis seed oil": "jojoba seed oil",
    "glycerine": "glycerin",
}

# Words that sometimes trail an ingredient on drug-facts labels.
TRAILING_NOISE = re.compile(r"\b(sunscreen|uv filter|skin protectant|acne treatment)\b\.?$", re.I)
PERCENT = re.compile(r"\(?\s*\d+(?:\.\d+)?\s*%\s*\)?")
HEADER = re.compile(r"^[^,]{2,90}:\s*$")  # "Protini Polypeptide Cream:"
CLAIM = re.compile(r"^\s*-?\s*[A-Za-z0-9][^,:]{1,60}:\s+\S")  # "Vitamin C: brightens..."
LABEL_PREFIX = re.compile(
    r"^(active ingredients?|inactive ingredients?|actives?|inactives?|other ingredients|ingredients|contains)\s*:\s*",
    re.I,
)
MAY_CONTAIN = re.compile(r"(\[\s*\+/-|\+/-|\bmay contain\b|\bpeut contenir\b).*$", re.I | re.S)
FOOTNOTE = re.compile(r"(\*+[^,]*$)")  # "*Organic" footnote at the very end


def _literal_list(raw: str) -> list[str]:
    raw = raw.strip()
    if raw.startswith("["):
        try:
            with warnings.catch_warnings():  # stray backslashes like "Water\Aqua" warn but parse fine
                warnings.simplefilter("ignore", SyntaxWarning)
                val = ast.literal_eval(raw)
            if isinstance(val, list):
                return [str(v) for v in val]
        except (ValueError, SyntaxError):
            pass
        # Fallback: strip brackets and quotes by hand.
        raw = raw.strip("[]")
        return [p.strip(" '\"") for p in re.split(r"'\s*,\s*'", raw)]
    return [raw]


def split_formulas(items: list[str]) -> tuple[list[tuple[str | None, str]], list[str]]:
    """Group list items into formulas.

    Returns ([(header_or_None, joined_text), ...], claims).
    Items that end with ':' start a new formula (kits). Items shaped like
    "Name: description" with no commas before the colon are marketing claims.
    Everything else is a continuation of the current formula.
    """
    formulas: list[list] = [[None, []]]
    claims: list[str] = []
    for it in items:
        s = it.strip()
        if not s:
            continue
        if HEADER.match(s):
            formulas.append([s.rstrip(": "), []])
            continue
        if CLAIM.match(s) and not LABEL_PREFIX.match(s) and s.count(",") < 3:
            claims.append(s)
            continue
        formulas[-1][1].append(s)
    out = []
    for header, parts in formulas:
        if not parts:
            continue
        text = ""
        for p in parts:
            if not text:
                text = p
            elif text.rstrip().endswith((",", ".", ";")):
                text = text.rstrip() + " " + p
            else:
                # Broken in the middle of an ingredient: join with a space.
                text = text.rstrip() + " " + p
        out.append((header, text))
    return out, claims


def split_top_level(text: str) -> list[str]:
    """Split on commas that are not inside brackets and not between digits
    (so '1,2-Hexanediol' and 'Water (Aqua, Eau)' stay whole)."""
    parts, buf, depth = [], [], 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch in ",;" and depth == 0:
            prev = text[i - 1] if i else ""
            nxt = text[i + 1] if i + 1 < len(text) else ""
            if ch == "," and prev.isdigit() and nxt.isdigit():
                buf.append(ch)
                continue
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def normalize_name(name: str) -> str:
    """Normalize one ingredient name to a comparable key."""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("’", "'").replace("–", "-").replace("—", "-")
    s = LABEL_PREFIX.sub("", s.strip())
    # Shade or part prefix glued to the first ingredient: "Chocolate: Water/Aqua/Eau".
    m = re.match(r"^[A-Za-z][A-Za-z0-9 '&-]{0,30}:\s*(\S.*)$", s)
    if m:
        s = m.group(1)
    s = PERCENT.sub(" ", s)
    s = re.sub(r"<[^<>]*>", " ", s)  # internal codes like "<iln41968>"
    s = s.replace("*", " ").replace("®", " ").replace("™", " ").replace("†", " ")
    s = s.lower()
    # Drop bracketed common names: "rosa canina (rose hip) seed oil" -> "rosa canina seed oil".
    inner = re.findall(r"\(([^()]*)\)", s)
    s_no_paren = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", " ", s)
    s_no_paren = re.sub(r"[()\[\]]", " ", s_no_paren)
    s = s_no_paren
    s = TRAILING_NOISE.sub("", s.strip())
    s = s.replace("\\", "/")
    s = re.sub(r"\s*/\s*", "/", s)
    s = re.sub(r"\s+", " ", s).strip(" .;:-'\"")
    # "ci 77891/titanium dioxide" -> keep the chemical name, drop the colour index.
    if "/" in s:
        parts = [p.strip() for p in s.split("/")]
        named = [p for p in parts if not re.fullmatch(r"ci ?\d{5}", p)]
        if 0 < len(named) < len(parts):
            s = "/".join(named)
    # "Water/Aqua/Eau" style.
    slash_key = s.replace("/", " ")
    if slash_key in SYNONYMS:
        return SYNONYMS[slash_key]
    if s in SYNONYMS:
        return SYNONYMS[s]
    # "Vitamin E (Tocopherol)" -> use the INCI name in brackets when the outside is a synonym key.
    if inner and s in ("vitamin e", "vitamin c", "vitamin a", "vitamin b5", "vitamin b3"):
        cand = re.sub(r"\s+", " ", inner[0]).strip()
        return SYNONYMS.get(cand, cand)
    return s


def alnum_key(name: str) -> str:
    """Spacing/punctuation-free key used to merge 'coco-glucoside' and 'coco glucoside'."""
    return re.sub(r"[^a-z0-9]", "", name)


COLORANT = re.compile(
    r"^(ci ?\d{5}|iron oxides?|(red|yellow|blue|green|orange|violet|black|ext\. violet) ?\d+( lake)?( \w+ lake)?"
    r"|(fd&c|d&c) .+|carmine|ultramarines?|manganese violet|ferric ferrocyanide|chromium oxide greens?"
    r"|chromium hydroxide green|ferric ammonium ferrocyanide|aluminum powder|bronze powder|copper powder)$"
)


def is_colorant(name: str) -> bool:
    """Pure colour additives. In makeup these change from shade to shade, so they
    are left out when comparing formulas (mica and titanium dioxide stay: they
    also build texture and coverage)."""
    return bool(COLORANT.match(name))


def _clean_text(text: str) -> list[str]:
    text = MAY_CONTAIN.sub("", text)
    out, seen = [], set()
    for part in split_top_level(text):
        part = FOOTNOTE.sub("", part) if part.strip().startswith("*") else part
        name = normalize_name(part)
        if not name or len(name) < 2 or not re.search(r"[a-z]", name):
            continue
        if len(name) > 80:  # sentence of marketing copy, not an ingredient
            continue
        if name in seen:  # keep first (highest) position only
            continue
        seen.add(name)
        out.append(name)
    return out


def _set_jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def parse_ingredients(raw, makeup: bool = False) -> tuple[list[str], dict]:
    """Parse one product's ingredient text.

    makeup=True turns on two makeup rules: colour additives are dropped (they
    vary by shade), and a listing with one formula per shade is kept as a
    single product when the shade formulas share the same base (set Jaccard
    >= 0.7 with the first shade once colours are removed). Real kits, whose
    parts are different formulas, are still dropped."""
    info = {"n_formulas": 0, "headers": [], "claims": [], "percents": [], "status": "ok"}
    if raw is None or (isinstance(raw, float)) or not str(raw).strip():
        info["status"] = "missing"
        return [], info
    items = _literal_list(str(raw))
    formulas, claims = split_formulas(items)
    info["claims"] = claims
    info["n_formulas"] = len(formulas)
    info["headers"] = [h for h, _ in formulas if h]
    if not formulas:
        info["status"] = "empty"
        return [], info
    lists = [_clean_text(t) for _, t in formulas]
    if makeup:
        lists = [[n for n in lst if not is_colorant(n)] for lst in lists]
        lists = [lst for lst in lists if len(lst) >= 2] or lists[:1]
    info["percents"] = [m.strip() for m in re.findall(r"[A-Za-z][A-Za-z \-]{2,40}\s\(?\d+(?:\.\d+)?\s*%", formulas[0][1])]
    out = lists[0]
    if len(lists) > 1:
        if makeup and all(_set_jaccard(lists[0], l) >= 0.7 for l in lists[1:]):
            info["status"] = "shades_merged"
        else:
            info["status"] = "multi_formula"  # kit: several different formulas, not comparable as one
    if len(out) < 2 and info["status"] in ("ok", "shades_merged"):
        info["status"] = "too_short"
    return out, info


def _dedupe(lst):
    out, seen = [], set()
    for n in lst:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _freq(lists) -> dict[str, int]:
    f: dict[str, int] = {}
    for lst in lists:
        for n in lst:
            f[n] = f.get(n, 0) + 1
    return f


def corpus_repair(lists: list[list[str]], min_known: int = 3) -> tuple[list[list[str]], dict]:
    """Fixes that need the whole catalog to decide safely.

    A name counts as "known" when it appears in at least `min_known` products.
    Each pass only touches rare names, and only when the fix turns them into
    known names, so common ingredients are never rewritten.

    1. Spelling variants that differ only in spaces or punctuation
       ("coco-glucoside" / "coco glucoside") -> the most common spelling.
    2. Comma inserted inside a name ("peg-8", "stearate") -> rejoin when the
       joined name is known and one half is rare.
    3. Comma dropped between two names ("... leaf extract glycyrrhiza glabra
       root extract") -> split when both halves are known.
    4. Bilingual slash names ("prunus armeniaca kernel oil/apricot kernel oil")
       -> the first part that is a known name. Polymer and ferment names,
       which use slashes in their real INCI names, are skipped.
    """
    stats = {}
    # 1
    counts: dict[str, dict[str, int]] = {}
    for lst in lists:
        for n in lst:
            counts.setdefault(alnum_key(n), {}).setdefault(n, 0)
            counts[alnum_key(n)][n] += 1
    canon = {k: max(v.items(), key=lambda kv: (kv[1], -len(kv[0])))[0] for k, v in counts.items()}
    stats["spelling_variants_merged"] = int(sum(len(v) - 1 for v in counts.values()))
    lists = [_dedupe([canon[alnum_key(n)] for n in lst]) for lst in lists]

    # 2
    freq = _freq(lists)
    rejoined = 0
    new_lists = []
    for lst in lists:
        out, i = [], 0
        while i < len(lst):
            if i + 1 < len(lst):
                j = f"{lst[i]} {lst[i + 1]}"
                if freq.get(j, 0) >= min_known and min(freq[lst[i]], freq[lst[i + 1]]) < min_known:
                    out.append(j)
                    rejoined += 1
                    i += 2
                    continue
            out.append(lst[i])
            i += 1
        new_lists.append(_dedupe(out))
    lists = new_lists
    stats["broken_names_rejoined"] = rejoined

    # 3
    freq = _freq(lists)
    splits = {}
    for n, c in freq.items():
        if c >= min_known or " " not in n:
            continue
        words = n.split(" ")
        for i in range(1, len(words)):
            a, b = " ".join(words[:i]), " ".join(words[i:])
            if a == b:  # "x extract x extract" duplicated at a line break
                splits[n] = [a]
                break
            if freq.get(a, 0) >= min_known and freq.get(b, 0) >= min_known:
                splits[n] = [a, b]
                break
    lists = [_dedupe([m for n in lst for m in splits.get(n, [n])]) for lst in lists]
    stats["glued_names_split"] = len(splits)

    # 4
    freq = _freq(lists)
    slash = {}
    for n, c in freq.items():
        if c >= min_known or "/" not in n:
            continue
        # Slashes are part of real INCI names for polymers and ferments
        # ("acrylates/c10-30 alkyl acrylate crosspolymer"): leave those alone.
        if re.search(r"polymer|ferment|filtrate|lysate|glycerides|silsesquioxane", n):
            continue
        for part in (p.strip() for p in n.split("/")):
            if freq.get(part, 0) >= min_known:
                slash[n] = part
                break
    lists = [_dedupe([slash.get(n, n) for n in lst]) for lst in lists]
    stats["slash_names_resolved"] = len(slash)
    stats["unique_ingredient_names"] = len(_freq(lists))
    return lists, stats
