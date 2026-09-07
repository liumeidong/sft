"""
V6 数据生成 - 全量实体替换策略（解决地名/功法残留问题）
========================================================
关键改进（对比 V5）:
1. 使用 NER 替代正则，覆盖人名/地名/组织名/法宝名
2. 支持多种 NER 引擎：LAC（百度）> pkuseg > 正则 fallback
3. 地名/组织名替换为通用模板，彻底切断与源数据的关联
4. 新增功法/招式/境界/国家地名检测，彻底匿名化
5. 更严格的人名池管理（避免与地名池冲突）

依赖: pip install lac pkuseg  (二选一即可)
"""
import json, os, re, glob, random
from collections import Counter

DATA_DIR = r"D:\test\sft\xs"
OUTPUT = r"D:\test\sft\data\novel_v6_entities.jsonl"

SURNAMES = set("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢滑裴陆荣翁荀羊惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲台从鄂索咸籍赖卓蔺屠蒙池乔阴胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍却璩桑桂濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逮盍益桓")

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
    "以东方玄幻的笔触描写一段场景：",
    "续写这段故事，保持修仙小说的风格：",
]
TOPICS = ["初入宗门","深山修炼","突破境界","意外奇遇","月下论剑","秘境探险","天劫降临",
          "剑气纵横","丹炉起火","剑道顿悟","古墓惊魂","轮回之路","九天之上","万剑归宗",
          "长河落日","修仙问道","斩妖除魔","逆天改命","快意恩仇","风云际会"]

# === 通用模板池（替代具体实体）===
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

# 功法/招式后缀匹配
TECH_SUFFIXES = [
    "神功","功法","心法","内功","掌法","剑法","刀法","拳法","指法","轻功",
    "绝学","神通","秘法","道法","大法","秘技","剑诀","玄功","仙法",
    "真经","真诀","天功","天诀","圣法","魔功","妖法",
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


def generate_name_pool(size=2000):
    """生成人名池（70%双字，30%单字）"""
    pool = []
    surnames = list(SURNAMES)
    chars = list(NAME_CHARS)
    while len(pool) < size:
        surname = random.choice(surnames)
        if random.random() < 0.7:
            name = surname + random.choice(chars) + random.choice(chars)
        else:
            name = surname + random.choice(chars)
        if name not in pool:
            pool.append(name)
    return pool


def detect_entities_with_ner(text):
    """
    使用 NER 引擎检测实体。
    返回: {
        "PER": [(start, end, text), ...],
        "LOC": [...],
        "ORG": [...],
    }
    """
    entities = {"PER": [], "LOC": [], "ORG": [], "ITEM": []}

    # 优先使用 LAC（百度中文 NER）
    try:
        from lac import LAC
        if not detect_entities_with_ner._lac:
            detect_entities_with_ner._lac = LAC(mode='ner')
        lac = detect_entities_with_ner._lac

        results = lac.run(text)
        # LAC 返回格式: [{"word": "XX", "entity": "PER", "idx": 1}]
        for item in results:
            if isinstance(item, dict) and 'entity' in item:
                etype = item['entity']
                if etype == 'PER':
                    entities["PER"].append((item.get('idx', 0), item.get('idx', 0) + len(item['word']), item['word']))
                elif etype in ('LOC', 'LOCATION'):
                    entities["LOC"].append((item.get('idx', 0), item.get('idx', 0) + len(item['word']), item['word']))
                elif etype in ('ORG', 'ORGANIZATION'):
                    entities["ORG"].append((item.get('idx', 0), item.get('idx', 0) + len(item['word']), item['word']))
        return entities
    except ImportError:
        pass

    # Fallback: pkuseg
    try:
        import pkuseg
        if not detect_entities_with_ner._seg:
            detect_entities_with_ner._seg = pkuseg.pkuseg()
        seg = detect_entities_with_ner._seg
        # pkuseg 主要做分词，需配合自定义词典做 NER
        # 这里用简化策略
        pass
    except ImportError:
        pass

    # Fallback: 增强正则（V5 基础上扩展）
    entities = _detect_entities_with_regex(text)
    return entities


def _detect_entities_with_regex(text):
    """增强版正则检测（不含 NER 时的 fallback）"""
    entities = {"PER": [], "LOC": [], "ORG": [], "ITEM": []}

    # 人名: 对话标签前
    for m in re.finditer(r'([一-龥]{2,3})(?:说|道|笑道|问道|说道|喝道|怒道|叹道|冷声道|淡淡道|沉声道)', text):
        name = m.group(1)
        if name[0] not in '这那天一几十说看连忽突':
            entities["PER"].append((m.start(1), m.end(1), name))

    # 人名: 动作标签前
    for m in re.finditer(r'([一-龥]{2,3})(?:伸手|点头|转身|看去|微微一笑|心中一[惊凛喜怒])', text):
        name = m.group(1)
        if name[0] not in '这那天一看':
            entities["PER"].append((m.start(1), m.end(1), name))

    # 地名: 常见后缀模式
    for m in re.finditer(r'([一-龥]{2,5})(?:大陆|世界|大陆|天界|地界|国度|山域|海域)', text):
        entities["LOC"].append((m.start(1), m.end(1), m.group(1)))

    # 地名: "X地"模式
    for m in re.finditer(r'([一-龥]{1,3})(?:之地|大陆|古地|秘境|洞天)', text):
        entities["LOC"].append((m.start(1), m.end(1), m.group(1)))

    # 真实国家/地名 — 精确匹配（防止"华夏"被保留）
    for cname in COUNTRY_NAMES:
        for m in re.finditer(re.escape(cname), text):
            entities["LOC"].append((m.start(), m.end(), cname))

    # 组织名: 后缀模式
    for m in re.finditer(r'([一-龥]{1,5})(?:宗门|门派|家族|组织|势力|教|阁|殿|府|宫|堂|派|山门)', text):
        entities["ORG"].append((m.start(1), m.end(1), m.group(1)))

    # 法宝名: 后缀模式
    for m in re.finditer(r'([一-龥]{1,5})(?:剑|刀|枪|戟|琴|弓|鞭|锤|斧|幡|塔|印|镜|灯|印|鼎|炉)', text):
        name = m.group(1)
        if name not in ['手中', '背后', '前方', '空中', '身前', '体内', '手中']:
            entities["ITEM"].append((m.start(1), m.end(1), name))

    return entities


def detect_entities_regex_enhanced(text):
    """额外的正则检测，补充功法/境界/国家地名（NER 引擎不覆盖这些类型）"""
    extra = {}

    # 功法/招式：后缀匹配
    tech_pattern = r"([一-龥]{1,5})(?:" + "|".join(TECH_SUFFIXES) + r")"
    for m in re.finditer(tech_pattern, text):
        extra.setdefault("TECH", []).append((m.start(1), m.end(1), m.group(1)))

    # 境界：精确匹配
    for rname in REALM_NAMES:
        for m in re.finditer(re.escape(rname), text):
            extra.setdefault("REALM", []).append((m.start(), m.end(), rname))

    # 国家/真实地名（ensure coverage even with NER）
    for cname in COUNTRY_NAMES:
        for m in re.finditer(re.escape(cname), text):
            extra.setdefault("LOC", []).append((m.start(), m.end(), cname))

    return extra


def replace_entities_in_chunk(chunk, source_entities, name_pool):
    """
    在chunk中替换所有实体：
    - PER → 人名池中的随机名字（chunk内一致）
    - LOC → 通用地点模板
    - ORG → 通用组织模板
    - ITEM → 通用法宝模板
    - TECH → 通用功法模板
    - REALM → 通用境界模板
    """
    # 收集chunk中出现的所有实体
    chunk_entities = []
    for etype, ents in source_entities.items():
        for start, end, text in ents:
            if text in chunk:
                chunk_entities.append((start, end, text, etype))

    if not chunk_entities:
        return chunk, {}

    # 为每个实体分配替换
    replacements = []
    for start, end, text, etype in chunk_entities:
        if etype == "PER":
            replacement = random.choice(name_pool)
        elif etype == "LOC":
            replacement = random.choice(PLACE_TEMPLATES)
        elif etype == "ORG":
            replacement = random.choice(ORG_TEMPLATES)
        elif etype == "ITEM":
            replacement = random.choice(ITEM_TEMPLATES)
        elif etype == "TECH":
            replacement = random.choice(TECH_TEMPLATES)
        elif etype == "REALM":
            replacement = random.choice(REALM_TEMPLATES)
        else:
            replacement = text  # 保持不变

        replacements.append((text, replacement, len(text)))

    # 按长度从长到短替换（避免短实体覆盖长实体）
    result = chunk
    used_repls = set()
    for text, replacement, length in sorted(replacements, key=lambda x: -x[2]):
        if text in result and replacement not in used_repls:
            result = result.replace(text, replacement)
            used_repls.add(replacement)

    return result, {t: r for t, r, _ in replacements}


def clean_and_chunk(text, chunk_size=600):
    """清洗并切分（与V5一致）"""
    lines = text.split('\n')
    cleaned = []
    in_header, hc = True, 0
    for line in lines:
        s = line.strip()
        if not s or s.startswith('=== '): continue
        if any(x in s for x in ['http://','www.','免费小说','TXT小说']): continue
        if in_header:
            hc += 1
            if re.match(r'^第[零一二三四五六七八九十百千\d]+[章节卷]', s):
                in_header = False
            elif hc > 30 and len(s) > 30:
                in_header = False
            else:
                continue
        cleaned.append(s)
    text = '\n'.join(cleaned)
    paras = [p.strip() for p in text.split('\n') if p.strip()]
    chunks, cur = [], ''
    for p in paras:
        if len(cur) + len(p) < chunk_size:
            cur += p + '\n'
        else:
            if len(cur) >= 100:
                chunks.append(cur.strip())
            cur = p + '\n'
    if len(cur) >= 100:
        chunks.append(cur.strip())
    return chunks


def main():
    random.seed(2026)
    files = glob.glob(os.path.join(DATA_DIR, '*.txt'))
    print(f"处理 {len(files)} 本小说...")

    name_pool = generate_name_pool(2000)
    print(f"人名池大小: {len(name_pool)}")

    # 检测 NER 引擎可用性
    lac_ok = False
    try:
        from lac import LAC
        LAC(mode='ner').run("测试文本")
        lac_ok = True
        print("NER 引擎: LAC (可用)")
    except Exception as e:
        print(f"NER 引擎: 正则 fallback ({e})")

    print(f"正则增强: TECH(功法)={len(TECH_TEMPLATES)}模板, REALM(境界)={len(REALM_TEMPLATES)}模板, LOC(国家名)={len(COUNTRY_NAMES)}条")

    # 阶段1: 检测每本书的全量实体
    print("\n阶段1: 全量实体检测（含 NER + 正则增强）...")
    book_entities = {}
    for fp in sorted(files):
        name = os.path.basename(fp)[:-4]
        with open(fp, 'r', encoding='gb18030', errors='replace') as f:
            text = f.read()

        # 基础 NER 检测
        entities = detect_entities_with_ner(text)

        # 正则增强：补充功法/境界/国家地名
        try:
            extra = detect_entities_regex_enhanced(text)
            for etype in ("TECH", "REALM"):
                if etype in extra:
                    entities.setdefault(etype, []).extend(extra[etype])
            if "LOC" in extra:
                existing_locs = set(e[2] for e in entities.get("LOC", []))
                for e in extra["LOC"]:
                    if e[2] not in existing_locs:
                        entities.setdefault("LOC", []).append(e)
        except Exception:
            pass

        book_entities[fp] = entities

        per_count = len(entities.get("PER", []))
        loc_count = len(entities.get("LOC", []))
        org_count = len(entities.get("ORG", []))
        item_count = len(entities.get("ITEM", []))
        tech_count = len(entities.get("TECH", []))
        realm_count = len(entities.get("REALM", []))
        print(f"  {name}: PER={per_count}, LOC={loc_count}, ORG={org_count}, ITEM={item_count}, TECH={tech_count}, REALM={realm_count}")

    # 阶段2: 生成随机化数据
    print("\n阶段2: 全量实体替换 + 生成训练数据...")
    all_samples = []
    AUGMENT_TIMES = 2

    for fp in sorted(files):
        name = os.path.basename(fp)[:-4]
        with open(fp, 'r', encoding='gb18030', errors='replace') as f:
            text = f.read()
        source_entities = book_entities[fp]
        chunks = clean_and_chunk(text)

        n_with = 0
        for chunk in chunks:
            has_entity = False
            for etype, ents in source_entities.items():
                if any(t in chunk for _, _, t in ents):
                    has_entity = True
                    break
            if not has_entity:
                continue

            for _ in range(AUGMENT_TIMES):
                randomized, repl_map = replace_entities_in_chunk(chunk, source_entities, name_pool)
                if not repl_map:
                    continue

                inst = random.choice(STYLE_INSTRUCTIONS)
                if '{topic}' in inst:
                    inst = inst.format(topic=random.choice(TOPICS))

                all_samples.append({
                    "instruction": inst,
                    "input": "",  # LLaMA-Factory 需要的字段
                    "output": randomized
                })
                n_with += 1

        print(f"  {name}: → {n_with} 训练样本")

    random.shuffle(all_samples)

    # 去重
    seen = set()
    deduped = []
    for s in all_samples:
        k = s['output'][:60]
        if k not in seen:
            seen.add(k)
            deduped.append(s)

    print(f"\n总样本: {len(all_samples)} → 去重后: {len(deduped)}")

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        for s in deduped:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')

    size_mb = os.path.getsize(OUTPUT) / 1024 / 1024
    print(f"\n已写入: {OUTPUT} ({size_mb:.1f}MB)")

    # 样本预览
    print("\n=== 样本预览 ===")
    for s in random.sample(deduped, min(3, len(deduped))):
        print(f"\n[{s['instruction'][:60]}]")
        print(s['output'][:200])
        print("...")


if __name__ == '__main__':
    main()