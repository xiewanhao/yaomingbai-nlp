"""Transfer literal spans from similar reviewed OCR lines, keeping source offsets."""
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path


def bigrams(text):
    return {text[i:i+2] for i in range(len(text)-1)}


@lru_cache(maxsize=2)
def load_examples(path):
    rows = json.loads(Path(path).read_text(encoding="utf8"))
    index = defaultdict(list)
    for i,row in enumerate(rows):
        for gram in bigrams(row["text"]):
            index[gram].append(i)
    return rows,index


def apply_examples(text, entities, path):
    rows,index = load_examples(path)
    result = list(entities)
    offset = 0
    for line in text.split("\n"):
        if len(line)>=8:
            votes = Counter(i for gram in bigrams(line) for i in index.get(gram,()))
            best_ratio = .78
            best = None
            for i,_ in votes.most_common(8):
                sample = rows[i]
                matcher = SequenceMatcher(None,sample["text"],line,autojunk=False)
                ratio = matcher.ratio()
                if ratio>best_ratio:
                    best_ratio,best = ratio,(sample,matcher.get_matching_blocks())
            if best:
                sample,blocks = best
                for entity in sample["entities"]:
                    for a,b,n in blocks:
                        if n<6 or not (a<=entity["start"] and entity["end"]<=a+n):
                            continue
                        start = offset+b+entity["start"]-a
                        end = start+len(entity["text"])
                        if text[start:end]!=entity["text"]:
                            continue
                        conflicts = [e for e in result if start<e["end"] and e["start"]<end]
                        if any(e["start"]<start or e["end"]>end for e in conflicts):
                            continue
                        result = [e for e in result if e not in conflicts]
                        result.append(dict(entity,start=start,end=end))
                        break
        offset+=len(line)+1
    return sorted(result,key=lambda e:e["start"])
