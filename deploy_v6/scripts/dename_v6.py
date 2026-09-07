"""
V6 数据生成 — NER 全实体替换（解决代词/地名残留问题）
============================================================
对比 V5 的改进：
  1. 使用 LAC 中文 NER 替代正则，自动识别人名/地名/组织名/物品名
  2. 所有实体类型全部替换，不留原始小说实体
  3. 人名池更大(5000+)，减少重复
  4. 数据格式适配 LLaMA-Factory (instruction+input+output)
  5. 输出同时包含 system/user/assistant 三段式
  6. 新增功法/招式/境界/国家地名检测，彻底匿名化

用法：
  python dename_v6.py \\
    --data_dir /data/xs \\
    --output /data/novel_v6.jsonl \\
    --augs 2 \\
    --chunk_size 600
"""
import json, os, re, glob, random, argparse
from collections import Counter

SURNAMES = list("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢滑裴陆荣翁荀羊惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲台从鄂索咸籍赖卓蔺屠蒙池乔阴胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍却璩桑桂濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逮盍益桓")
NAME_CHARS = (
    "天云风雨雷霆轩辰宇宙乾坤玄明暗光寒霜雪冰火炎焰阳月星"
    "河海洋江湖山岳峰岭原野林木枫梅松柏竹梧桐花草凡尘世间"
    "空虚无极阴阳大小高低长短青白朱玄紫赤红橙黄绿蓝靛粉灰"
    "金银铜铁钢锋利剑刀枪戟戈矛盾甲胄铠靖宁安康乐喜怒哀乐"
)
STYLE_INSTRUCTIONS = [
    "写一段武侠玄幻风格的小说片段：", "描写一个修仙世界的场景：",
    "写一段关于「{topic}」的故事：", "以仙侠文风写一段情节紧凑的文字：",
    "写一段具有东方玄幻色彩的小说内容：", "描写一段修炼突破的场景：",
    "写一段剑客对决的紧张片段：", "描写一个宗门日常的场景：",
    "写一段法宝争夺的场景：", "描写主角在秘境中的奇遇：",
    "写一段宗门论道的场景：", "描写一段渡劫飞升的画面：",
    "以东方玄幻的笔触描写一段场景：", "续写这段故事，保持修仙小说的风格：",
]
TOPICS = ["初入宗门","深山修炼","突破境界","意外奇遇","月下论剑","秘境探险","天劫降临",
          "剑气纵横","丹炉起火","剑道顿悟","古墓惊魂","轮回之路","九天之上","万剑归宗",
          "长河落日","修仙问道","斩妖除魔","逆天改命","快意恩仇","风云际会"]
PLACE_TEMPLATES = [
    "某地","远方","那片土地","异世界","某个大陆","遥远的国度",
    "某山","某谷","某城","某国","某州","某域","某地界",
]
ORG_TEMPLATES = [
    "某门派","那个宗门","某组织","异世势力","某教","某宗","某阁",
    "某殿","某府","某堂","某宫","某派","某山门",
]
ITEM_TEMPLATES = [
    "某法宝","那件宝物","某利器","异世神物","某飞剑","某灵器",
    "某丹药","某符箓","某法器","某圣物",
]
TECH_TEMPLATES = [
    "某功法","某种功法","那门功法","某秘术","某种神通",
    "一门绝学","某神功","某心法","某剑诀","某玄功",
]
REALM_TEMPLATES = [
    "某个境界","更高的境界","新的境界","某种境界",
    "某层境界","某一境界","那样的境界",
]

# 功法/招式后缀匹配 (长后缀在前, re alternation 按顺序匹配)
TECH_SUFFIXES = [
    "神功","功法","心法","心经","内功","掌法","剑法","刀法","拳法","指法","轻功",
    "绝学","神通","秘法","道法","大法","秘技","剑诀","玄功","仙法",
    "真经","真诀","天功","天诀","圣法","魔功","妖法","明尊",
    "霸体","圣体","神体","道体","真体","灵体",
    "神眼","天眼","法眼","金身","神光","圣光",
    "真火","神火","天火","异火",
    "剑意","剑气","刀意","拳意","枪意","剑势","刀势",
    "领域","法相","神念","神识","灵识","真元","灵力","法力",
    "仙术","法术","咒术","禁术","秘术","阵术","符术",
]
# 修炼境界
REALM_NAMES = [
    "筑基","金丹","元婴","化神","炼气","大乘","渡劫","合体",
    "分神","出窍","开光","融合","心动","灵寂","旋照","辟谷",
    "练气","结丹","炼虚","还虚",
    "仙人","真仙","金仙","大罗","准圣","圣人",
    "大帝","至尊","神王","神皇","神帝","道祖",
    "炼气期","筑基期","金丹期","元婴期","化神期","炼虚期",
    "合体期","大乘期","渡劫期",
    "炼气境","筑基境","金丹境","元婴境","化神境",
    "先天","后天","紫府","天罡","地煞",
]
# 国家/真实地名（需匿名化，防止模型学到真实地理名称）
COUNTRY_NAMES = [
    "华夏","中原","九州","大唐","大宋","大秦","大楚","大周",
    "元朝","明朝","清朝","大汉","大晋","大隋",
    "中国","天朝","东土","中土","西域","北疆","南疆",
    "京城","长安","洛阳","金陵","杭州","苏州","扬州",
    "帝都","皇城","长安城","洛阳城","金陵城",
    "武林","江湖","天庭","仙界","人间界","凡间",
    "东域","西域","南域","北域","中域","东洲","西洲","南洲","北洲","中洲",
    "神州","圣域","魔域","妖域","灵域","蛮域",
    "东海","南海","西海","北海","东海之滨","南海之滨",
]


def gen_name_pool(size: int = 5000) -> list[str]:
    pool: list[str] = []
    for _ in range(size * 3):
        s = random.choice(SURNAMES)
        if random.random() < 0.7:
            n = s + random.choice(NAME_CHARS) + random.choice(NAME_CHARS)
        else:
            n = s + random.choice(NAME_CHARS)
        if n not in pool:
            pool.append(n)
            if len(pool) >= size:
                break
    return pool


_LAC_INSTANCE = None


def _get_lac():
    """全局 LAC 实例缓存 — 避免每次调用都初始化(极慢)"""
    global _LAC_INSTANCE
    if _LAC_INSTANCE is None:
        from lac import LAC
        _LAC_INSTANCE = LAC(mode="ner")
    return _LAC_INSTANCE


def detect_entities_lac(text: str) -> dict:
    """使用 LAC NER 检测实体 (PER/LOC/ORG)。LAC 2.1.2 返回 begin/end 字段。"""
    lac = _get_lac()
    results = lac.run(text)
    entities: dict = {}
    for item in results:
        etype = item.get("entity", "")
        word = item.get("word", "")
        begin = item.get("begin", item.get("idx", 0))
        if not word or len(word) < 2:
            continue
        end = begin + len(word)
        if etype in ("PER", "PERSON"):
            entities.setdefault("PER", []).append((begin, end, word))
        elif etype in ("LOC", "LOCATION"):
            entities.setdefault("LOC", []).append((begin, end, word))
        elif etype in ("ORG", "ORGANIZATION"):
            entities.setdefault("ORG", []).append((begin, end, word))
    return entities


def detect_entities_regex(text: str) -> dict:
    """正则 fallback / 增强 — 覆盖 NER 不可用的场景，并补充功法/境界/真实地名"""
    entities: dict = {}

    # 人名: 对话标签
    for m in re.finditer(r"([一-龥]{2,3})(?:说|道|笑道|问道|喝道|怒道|叹道|淡淡道|沉声道)", text):
        n = m.group(1)
        if n[0] not in "这那天一几十说看连忽突":
            entities.setdefault("PER", []).append((m.start(1), m.end(1), n))

    # 人名: 动作标签
    for m in re.finditer(r"([一-龥]{2,3})(?:伸手|点头|转身|看去|微微一笑|心中一[惊凛喜怒])", text):
        n = m.group(1)
        if n[0] not in "这那天一看":
            entities.setdefault("PER", []).append((m.start(1), m.end(1), n))

    # 地名: 后缀模式
    for m in re.finditer(r"([一-龥]{2,5})(?:大陆|天界|地界|国度|山域|海域|之境|古道)", text):
        entities.setdefault("LOC", []).append((m.start(1), m.end(1), m.group(1)))
    for m in re.finditer(r"([一-龥]{1,3})(?:之地|秘境|洞天|遗迹)", text):
        entities.setdefault("LOC", []).append((m.start(1), m.end(1), m.group(1)))

    # 真实国家/地名 — 精确匹配（防止"华夏"被保留）
    for cname in COUNTRY_NAMES:
        for m in re.finditer(re.escape(cname), text):
            entities.setdefault("LOC", []).append((m.start(), m.end(), cname))

    # 组织名
    for m in re.finditer(r"([一-龥]{1,5})(?:宗门|门派|家族|势力|教|阁|殿|府|宫|堂|山门)", text):
        entities.setdefault("ORG", []).append((m.start(1), m.end(1), m.group(1)))

    # 法宝/物品
    for m in re.finditer(r"([一-龥]{1,5})(?:仙剑|神剑|古剑|玉简|法宝|神器|灵丹|圣物)", text):
        entities.setdefault("ITEM", []).append((m.start(1), m.end(1), m.group(1)))

    # 功法/招式：后缀匹配 — 捕获整体(前缀+后缀)以便整体替换
    tech_pattern = r"([一-龥]{1,6})(?:" + "|".join(TECH_SUFFIXES) + r")"
    for m in re.finditer(tech_pattern, text):
        # 存整体 (m.group(0)), 替换时整条功法名一起换掉, 不留残尾
        entities.setdefault("TECH", []).append((m.start(), m.end(), m.group(0)))

    # 境界：精确匹配
    for rname in REALM_NAMES:
        for m in re.finditer(re.escape(rname), text):
            entities.setdefault("REALM", []).append((m.start(), m.end(), rname))

    return entities


def detect_entities(text: str) -> dict:
    """LAC NER 为主, regex 始终补充(TECH/REALM/COUNTRY + PER 兜底)。
    LAC 可用时 PER 由 LAC 主导, regex PER 补充漏检; LAC 不可用时 regex 全覆盖。"""
    entities: dict = {}
    lac_ok = False
    try:
        entities = detect_entities_lac(text)
        lac_ok = bool(entities)
    except Exception:
        pass
    # regex 始终运行 — 补充 LAC 不覆盖的 TECH/REALM/COUNTRY, 以及 PER 兜底
    try:
        regex_entities = detect_entities_regex(text)
        # LAC 不可用 → regex 全覆盖 PER/LOC/ORG/ITEM
        if not lac_ok:
            for etype in ("PER", "LOC", "ORG", "ITEM"):
                if etype in regex_entities:
                    entities.setdefault(etype, []).extend(regex_entities[etype])
        else:
            # LAC 可用 → regex PER 补充漏检(去重: 同 (start,end) 不重复)
            if "PER" in regex_entities:
                existing = set((e[0], e[1]) for e in entities.get("PER", []))
                for e in regex_entities["PER"]:
                    if (e[0], e[1]) not in existing:
                        entities.setdefault("PER", []).append(e)
                        existing.add((e[0], e[1]))
        # TECH/REALM 始终由 regex 提供 (LAC 不覆盖)
        for etype in ("TECH", "REALM"):
            if etype in regex_entities:
                entities.setdefault(etype, []).extend(regex_entities[etype])
        # LOC 合并 — COUNTRY_NAMES 是补充, 不覆盖 LAC 结果
        if "LOC" in regex_entities:
            existing_locs = set(e[2] for e in entities.get("LOC", []))
            for e in regex_entities["LOC"]:
                if e[2] not in existing_locs:
                    entities.setdefault("LOC", []).append(e)
                    existing_locs.add(e[2])
    except Exception:
        pass
    return entities


def clean_chunk(text: str, chunk_size: int = 600) -> list[str]:
    lines = text.split("\n")
    cleaned, in_header, hc = [], True, 0
    for line in lines:
        s = line.strip()
        if not s or s.startswith("=== "):
            continue
        if any(x in s for x in ["http://", "www.", "免费小说", "TXT小说"]):
            continue
        if in_header:
            hc += 1
            if re.match(r"^第[零一二三四五六七八九十百千\d]+[章节卷]", s):
                in_header = False
            elif hc > 30 and len(s) > 30:
                in_header = False
            else:
                continue
        cleaned.append(s)

    text = "\n".join(cleaned)
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) < chunk_size:
            cur += p + "\n"
        else:
            if len(cur) >= 100:
                chunks.append(cur.strip())
            cur = p + "\n"
    if len(cur) >= 100:
        chunks.append(cur.strip())
    return chunks


def replace_entities(chunk: str, entities: dict, name_pool: list[str]) -> tuple[str, dict]:
    chunk_ents = []
    for etype, ents in entities.items():
        for s, e, text in ents:
            if text in chunk:
                chunk_ents.append((text, etype))

    if not chunk_ents:
        return chunk, {}

    mapping: dict[str, str] = {}
    used = set()
    for text, etype in chunk_ents:
        if text in mapping:
            continue
        if etype == "PER":
            repl = random.choice(name_pool)
        elif etype == "LOC":
            repl = random.choice(PLACE_TEMPLATES)
        elif etype == "ORG":
            repl = random.choice(ORG_TEMPLATES)
        elif etype == "ITEM":
            repl = random.choice(ITEM_TEMPLATES)
        elif etype == "TECH":
            repl = random.choice(TECH_TEMPLATES)
        elif etype == "REALM":
            repl = random.choice(REALM_TEMPLATES)
        else:
            repl = text
        # 仅 PER 强制全局唯一; 其他类型模板有限, 允许复用 (避免耗尽后保留原文导致实体残留)
        if etype == "PER":
            while repl in used:
                repl = random.choice(name_pool)
            used.add(repl)
        mapping[text] = repl

    result = chunk
    for text in sorted(mapping, key=len, reverse=True):
        result = result.replace(text, mapping[text])
    return result, mapping


def process_jsonl(input_path: str, output_path: str, name_pool: list[str], augs: int):
    """二次清洗模式: 读已有 JSONL (如 V5), 对每条 output 重跑实体检测+替换,
    补上 V5 漏掉的 TECH/REALM/COUNTRY_NAMES。保留原 instruction。"""
    samples = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            text = rec.get("output", "")
            if not text or len(text) < 30:
                continue
            ents = detect_entities(text)
            inst = rec.get("instruction", random.choice(STYLE_INSTRUCTIONS))
            for _ in range(augs):
                out, repl_map = replace_entities(text, ents, name_pool)
                if not repl_map:
                    # 即使没检测到新实体, 也保留原样(已清洗过)
                    out = text
                samples.append({"instruction": inst, "input": "", "output": out})

    random.shuffle(samples)
    seen, deduped = set(), []
    for s in samples:
        k = s["output"][:60]
        if k not in seen:
            seen.add(k)
            deduped.append(s)
    return deduped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="/data/xs")
    ap.add_argument("--output", default="/data/novel_v6.jsonl")
    ap.add_argument("--augs", type=int, default=2, help="每段增强次数")
    ap.add_argument("--chunk_size", type=int, default=600)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--input_jsonl", default=None,
                    help="二次清洗模式: 读已有 JSONL (如 V5) 对 output 重跑实体替换, 跳过源 txt 流程")
    args = ap.parse_args()

    random.seed(args.seed)
    name_pool = gen_name_pool(5000)
    print(f"人名池大小: {len(name_pool)}")

    # 检测 NER 引擎可用性
    lac_ok = False
    try:
        from lac import LAC
        LAC(mode="ner").run("测试文本")
        lac_ok = True
        print("NER 引擎: LAC (可用)")
    except Exception as e:
        print(f"NER 引擎: 正则 fallback ({e})")

    print(f"正则增强: TECH(功法)={len(TECH_TEMPLATES)}模板, REALM(境界)={len(REALM_TEMPLATES)}模板, LOC(国家名)={len(COUNTRY_NAMES)}条")

    # 二次清洗模式: 直接处理已有 JSONL
    if args.input_jsonl:
        print(f"\n[二次清洗] 输入: {args.input_jsonl}")
        deduped = process_jsonl(args.input_jsonl, args.output, name_pool, args.augs)
        print(f"\n总样本(去重): {len(deduped)}")
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            for s in deduped:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        size_mb = os.path.getsize(args.output) / 1024 / 1024
        print(f"输出: {args.output} ({size_mb:.1f} MB)")
        print("\n=== 样本预览 ===")
        for s in random.sample(deduped, min(3, len(deduped))):
            print(f"\n[{s['instruction']}]")
            print(s["output"][:200], "...")
        return

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.txt")))
    print(f"源文件数: {len(files)}")

    # 阶段1: 检测实体
    print("\n[1/3] 实体检测...")
    book_ents = {}
    for fp in files:
        with open(fp, encoding="gb18030", errors="replace") as f:
            text = f.read()
        ents = detect_entities(text)
        book_ents[fp] = ents
        name = os.path.basename(fp)[:-4]
        stats = ", ".join(f"{k}={len(v)}" for k, v in ents.items())
        print(f"  {name}: {stats}")

    # 阶段2: 生成数据
    print("\n[2/3] 生成训练数据...")
    samples = []
    for fp in files:
        with open(fp, encoding="gb18030", errors="replace") as f:
            text = f.read()
        ents = book_ents[fp]
        chunks = clean_chunk(text, args.chunk_size)
        name = os.path.basename(fp)[:-4]
        n = 0
        for chunk in chunks:
            # 检查是否有任何实体出现在该 chunk 中
            has_ent = False
            for etype in ("PER", "LOC", "ORG", "ITEM", "TECH", "REALM"):
                if not has_ent:
                    for _, _, t in ents.get(etype, []):
                        if t in chunk:
                            has_ent = True
                            break
            if not has_ent:
                continue

            for _ in range(args.augs):
                out, repl_map = replace_entities(chunk, ents, name_pool)
                if not repl_map:
                    continue
                inst = random.choice(STYLE_INSTRUCTIONS)
                if "{topic}" in inst:
                    inst = inst.format(topic=random.choice(TOPICS))
                samples.append({
                    "instruction": inst,
                    "input": "",
                    "output": out,
                })
                n += 1
        print(f"  {name}: {n} 样本")

    random.shuffle(samples)
    seen, deduped = set(), []
    for s in samples:
        k = s["output"][:60]
        if k not in seen:
            seen.add(k)
            deduped.append(s)

    print(f"\n总样本: {len(samples)} → 去重: {len(deduped)}")
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for s in deduped:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    size_mb = os.path.getsize(args.output) / 1024 / 1024
    print(f"输出: {args.output} ({size_mb:.1f} MB)")

    print("\n=== 样本预览 ===")
    for s in random.sample(deduped, min(3, len(deduped))):
        print(f"\n[{s['instruction']}]")
        print(s["output"][:200], "...")


if __name__ == "__main__":
    main()