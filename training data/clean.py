import json, re, glob

FIX = {"\u2019":"'", "\u2018":"'", "\u201c":'"', "\u201d":'"', "\u2014":" - ", "\u2013":"-",
       "\u2026":"...", "\u00a0":" ", "\u200b":""}
SPAM = re.compile(r"Smart Broke|Zor Veyl|Dorian Caine|Obscured Principles|Distressed Property|Crypto Currency|whatsapp|telegram|\btrad(er|ing)\b|liquidated|forex|bitcoin|"
                  r"\bpromo ?sm\b|giveaway|dm me|click my", re.I)
BADCH = set("@#`|[]\\~^{}<>")

seen, lines = set(), []
for f in sorted(glob.glob("*.info.json")):
    for c in json.load(open(f)).get("comments", []):
        t = c.get("text", "")
        for a, b in FIX.items():
            t = t.replace(a, b)
        t = re.sub(r"https?\S+|www\.\S+", "", t)
        t = re.sub(r"@\S+", "", t)
        t = re.sub(r"\b\d{1,2}:\d{2}(:\d{2})?\b", "", t)
        t = t.encode("ascii", "ignore").decode()
        t = re.sub(r"(.)\1{4,}", r"\1\1\1", t)
        t = re.sub(r"\s+", " ", t).strip()
        if not (15 <= len(t) <= 280): continue
        if SPAM.search(t): continue
        if any(ch in BADCH for ch in t): continue
        if sum(ch.isalpha() for ch in t) < 0.6 * len(t): continue
        key = re.sub(r"\W+", "", t.lower())[:50]
        if key in seen: continue
        seen.add(key); lines.append(t)

open("input_clean.txt", "w").write("\n".join(lines) + "\n")
text = "\n".join(lines)
print(len(lines), "comments,", len(text), "chars,", len(set(text)), "unique chars")
