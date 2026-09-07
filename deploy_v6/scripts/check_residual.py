import json

words = ["太阳真经", "烈火明尊", "元婴", "化神", "大唐", "长安", "中原"]
hits = {w: [] for w in words}
counts = {w: 0 for w in words}

with open("/data/novel_v6_data/novel_v6.jsonl", encoding="utf-8") as f:
    for line in f:
        try:
            rec = json.loads(line)
        except Exception:
            continue
        t = rec.get("output", "")
        for w in words:
            if w in t:
                counts[w] += 1
                if len(hits[w]) < 2:
                    idx = t.find(w)
                    ctx = t[max(0, idx - 20):idx + len(w) + 20].replace("\n", " ")
                    hits[w].append(ctx)

for w in words:
    print(f"=== {w} (lines={counts[w]}) ===")
    for c in hits[w]:
        print(f"  ...{c}...")
    print()
