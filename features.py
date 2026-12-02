VOWELS = set("aeiou")
RARE_FIL = set("cfjqvxz")

FIL_PREFIXES = ("mag", "nag", "pag", "naka", "maka", "maki", "pinaka", "ika", "ipa", "ma", "na", "pa", "ka", "i", "um", "in")
FIL_SUFFIXES = ("han", "hin", "an", "in", "ng")
FIL_INFIXES = ("um", "in")

ENG_PREFIXES = ("un", "re", "dis", "pre", "non", "mis", "inter", "sub", "anti", "de", "over")
ENG_SUFFIXES = ("ing", "tion", "sion", "ment", "ness", "less", "ful", "able", "ed", "ly", "er", "est", "ous", "ive", "ity")
ENG_CLUSTERS = ("th", "sh", "ch", "ph", "wh", "qu", "ck", "ee", "oo", "ea", "ll", "ss", "tt")


def ends_with_any(w, endings):
    return int(any(w.endswith(e) for e in endings))


def starts_with_any(w, starts):
    return int(any(w.startswith(s) for s in starts))


def count_clusters(w, clusters):
    return sum(w.count(c) for c in clusters)


def has_fil_infix(w):
    return int(len(w) > 4 and w[0] not in VOWELS and w[1:3] in FIL_INFIXES and w[3] in VOWELS)


def has_reduplication(w):
    w = w.replace("-", "")
    for size in range(2, len(w) // 2 + 1):
        for start in range(len(w) - 2 * size + 1):
            if w[start:start + size] == w[start + size:start + 2 * size]:
                return 1
    return 0


def is_fil_hyphenated(w):
    if "-" not in w:
        return 0
    left, _, right = w.partition("-")
    return int(left in right or right.startswith(left) or left.endswith(("ng", "g")))


def longest_run(w):
    best = run = 1 if w else 0
    for a, b in zip(w, w[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def word_features(tokens, i):
    w = tokens[i]
    lw = w.lower()
    letters = [c for c in lw if c.isalpha()]
    n = max(len(letters), 1)
    vowels = sum(c in VOWELS for c in letters)
    prev = tokens[i - 1] if i > 0 else ""
    nxt = tokens[i + 1] if i < len(tokens) - 1 else ""
    is_symbol = int(not any(c.isalnum() for c in w))

    feats = {
        "is_symbol": is_symbol,
        "has_digit": int(any(c.isdigit() for c in w)),
        "len": len(w),
        "is_single": int(len(w) == 1),
        "is_first": int(i == 0),
        "is_cap": int(w[:1].isupper()),
        "upper_count": sum(c.isupper() for c in w),
        "cap_not_first": int(w[:1].isupper() and i > 0 and prev not in {".", "?", "!"}),
        "prev_cap": int(prev[:1].isupper()),
        "next_cap": int(nxt[:1].isupper()),
        "prev_symbol": int(prev != "" and not any(c.isalnum() for c in prev)),
    }
    if is_symbol:
        return feats

    feats.update({
        "vowel_count": vowels,
        "consonant_count": n - vowels,
        "vowel_ratio": vowels / n,
        "ends_vowel": int(lw[-1:] in VOWELS),
        "rare_fil": sum(c in RARE_FIL for c in letters),
        "has_ng": int("ng" in lw),
        "has_hyphen": int("-" in w),
        "fil_hyphenated": is_fil_hyphenated(lw),
        "reduplication": has_reduplication(lw),
        "longest_run": longest_run(lw),
        "fil_prefix": starts_with_any(lw, FIL_PREFIXES),
        "fil_suffix": ends_with_any(lw, FIL_SUFFIXES),
        "fil_infix": has_fil_infix(lw),
        "eng_prefix": starts_with_any(lw, ENG_PREFIXES),
        "eng_suffix": ends_with_any(lw, ENG_SUFFIXES),
        "eng_clusters": count_clusters(lw, ENG_CLUSTERS),
        "suf2": lw[-2:],
        "suf3": lw[-3:],
        "pre2": lw[:2],
        "pre3": lw[:3],
    })
    return feats


def sentence_features(tokens):
    return [word_features(tokens, i) for i in range(len(tokens))]
