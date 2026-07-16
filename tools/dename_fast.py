"""
Fast novel de-naming: regex context patterns + surname + frequency.
No jieba needed — 100x faster.
"""
import json, os, re, glob, chardet, random
from collections import Counter

DATA_DIR = r"D:\test\sft\xs"
OUTPUT = r"D:\test\sft\novel_denamed.jsonl"

SURNAMES = set("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮下齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯咎管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢滑裴陆荣翁荀羊於惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲台从鄂索咸籍赖卓蔺屠蒙池乔阴郁胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍却璩桑桂濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逮盍益桓公")

COMMON = {'一个','这个','那个','有些','这么','那么','什么','怎么','可以','已经','没有','但是',
          '不过','虽然','因为','所以','如果','忽然','突然','顿时','立刻','马上','眼前','心中',
          '手掌','身体','目光','声音','气息','天地','虚空','无穷','不过','只是','直到','只见',
          '一声','一股','一道','一片','一道','一层','一丝','一缕','一阵','一切','一般','一般',
          '人','的','地','得','了','着','也','就','都','还','要','把','被','让','给','从','到',
          '在','和','与','或','而','但','却','只','又','再','更','很','最','太','极','越',
          '这','那','哪','谁','什么','怎么','几','多','小','大','上','下','中','里','外'}

REPLACEMENTS = {
    '主角': ['[主角]','[少年]','[青年]'],
    '配角': ['[道友]','[同伴]','[师兄]'],
    '长辈': ['[长老]','[前辈]','[师父]','[老者]'],
}

STYLE_INSTRUCTIONS = [
    "写一段武侠玄幻风格的小说片段：", "描写一个修仙世界的场景：",
    "写一段关于「{topic}」的故事：", "以仙侠文风写一段情节紧凑的文字：",
    "写一段具有东方玄幻色彩的小说内容：", "描写一段修炼突破的场景：",
    "写一段剑客对决的紧张片段：", "描写一个宗门日常的场景：",
]
TOPICS = ["初入宗门","深山修炼","突破境界","意外奇遇","月下论剑","秘境探险","天劫降临",
          "剑气纵横","丹炉起火","剑道顿悟","古墓惊魂","轮回之路","九天之上","万剑归宗",
          "长河落日","修仙问道","斩妖除魔","逆天改命","快意恩仇","风云际会"]


def extract_names_regex(text):
    """Extract names using fast regex context patterns + surname matching"""
    names = Counter()

    # Pattern 1: "XXX说/道/笑道/问道/说道/喝道/怒道/叹道" - 95% accurate
    for m in re.finditer(r'([一-龥]{2,3})(?:说|道|笑道|问道|说道|喝道|怒道|叹道|冷声道|淡淡道|沉声道|大叫|惊呼)', text):
        name = m.group(1)
        if name not in COMMON and name[0] not in '这那天一几十说看':
            names[name] += 1

    # Pattern 2: Surname + 1-2 chars that appear frequently
    for m in re.finditer(r'([' + ''.join(SURNAMES) + r'])([一-龥]{1,2})', text):
        full = m.group(0)
        if full not in COMMON and len(full) >= 2:
            # Check if this character speaks or acts
            pass  # Will be filtered by frequency below

    # Pattern 3: "XXX伸手/点头/转身/看去" etc
    for m in re.finditer(r'([一-龥]{2,3})(?:伸手|点头|转身|看去|微微一笑|心中一[惊凛喜怒])', text):
        name = m.group(1)
        if name not in COMMON and name[0] not in '这那天一看':
            names[name] += 1

    return names


# Add common non-name words that appear before speech verbs
NOT_NAMES = set("""
连忙 突然 失声 不禁 不由 忍不住 急忙 赶忙 赶紧 立刻 顿时 当即 马上 回头 转身
抬头 低头 摇头 点头 起身 站起 坐下 走来 走去 看去 望去 冷笑 苦笑 大哭 大吼
大喝 大叫 惊呼 怒吼 暴喝 闷哼 喃喃 嘀咕 轻叹 叹息 咳嗽 喘息 微微一笑
微微皱眉 冷哼一声 冷哼一声 冷声 淡然 淡淡 轻声 低声 沉声 高声 大声 小声
随口 随口道 淡淡道 冷声道 轻声问 低声问 一呆 一怔 一凛 一惊 一喜 一怒
心中一凛 心中一喜 心中一怒 心中一惊 心中大怒 心中一沉 心中一痛
""".split())

def build_name_map(all_names):
    """Build replacement dictionary - surname required"""
    name_map = {}
    idx = 0
    for name, count in all_names.most_common(200):
        if count < 15:
            break
        if len(name) < 2 or len(name) > 3:
            continue
        if name in COMMON or name in NOT_NAMES:
            continue
        # MUST start with a Chinese surname
        if name[0] not in SURNAMES:
            continue
        if idx < 5:
            name_map[name] = random.choice(REPLACEMENTS['主角'])
        elif idx < 15:
            name_map[name] = random.choice(REPLACEMENTS['配角'])
        else:
            name_map[name] = random.choice(REPLACEMENTS['长辈'])
        idx += 1

    return name_map


def clean_and_chunk(text, chunk_size=600):
    """Clean headers and chunk"""
    lines = text.split('\n')
    cleaned = []
    in_header, hc = True, 0
    for line in lines:
        s = line.strip()
        if not s or s.startswith('=== '): continue
        if any(x in s for x in ['http://','www.','免费小说','TXT小说']): continue
        if in_header:
            hc += 1
            if re.match(r'^第[零一二三四五六七八九十百千\d]+[章节卷]', s): in_header = False
            elif hc > 30 and len(s) > 30: in_header = False
            else: continue
        cleaned.append(s)
    text = '\n'.join(cleaned)
    # Chunk
    paras = [p.strip() for p in text.split('\n') if p.strip()]
    chunks, cur = [], ''
    for p in paras:
        if len(cur) + len(p) < chunk_size: cur += p + '\n'
        else:
            if len(cur) >= 100: chunks.append(cur.strip())
            cur = p + '\n'
    if len(cur) >= 100: chunks.append(cur.strip())
    return chunks


def dename(text, name_map):
    result = text
    for name in sorted(name_map, key=len, reverse=True):
        result = result.replace(name, name_map[name])
    return result


def main():
    files = glob.glob(os.path.join(DATA_DIR, '*.txt'))
    print(f"Processing {len(files)} novels...\n")

    # Phase 1: Extract names
    all_names = Counter()
    for fp in sorted(files):
        name = os.path.basename(fp)[:-4]
        enc = 'gb18030'
        with open(fp, 'r', encoding=enc, errors='replace') as f:
            text = f.read()
        names = extract_names_regex(text)
        all_names.update(names)
        print(f"  {name}: {len(names)} name candidates (top: {names.most_common(5)})")

    name_map = build_name_map(all_names)
    print(f"\n  Detected {len(name_map)} names:")
    for n, r in list(name_map.items())[:20]:
        print(f"    {n} → {r}")

    # Phase 2: Generate denamed training data
    print(f"\n=== Generating training data ===")
    all_samples = []
    for fp in sorted(files):
        name = os.path.basename(fp)[:-4]
        with open(fp, 'r', encoding='gb18030', errors='replace') as f:
            text = f.read()
        chunks = clean_and_chunk(text)
        n = 0
        for chunk in chunks:
            d = dename(chunk, name_map)
            if '[' in d:  # Only include chunks that had names replaced
                inst = random.choice(STYLE_INSTRUCTIONS)
                if '{topic}' in inst:
                    inst = inst.format(topic=random.choice(TOPICS))
                all_samples.append({"instruction": inst, "output": d})
                n += 1
        print(f"  {name}: {n} denamed chunks")

    random.shuffle(all_samples)
    # Dedup
    seen = set()
    deduped = []
    for s in all_samples:
        k = s['output'][:60]
        if k not in seen:
            seen.add(k); deduped.append(s)

    print(f"\n  Total: {len(deduped)} samples")
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        for s in deduped:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')
    print(f"  Written: {OUTPUT} ({os.path.getsize(OUTPUT)/1024/1024:.1f}MB)")

    # Show samples
    for s in random.sample(deduped, min(3, len(deduped))):
        print(f"\n  [{s['instruction'][:50]}...]")
        print(f"  {s['output'][:150]}...")

if __name__ == '__main__':
    main()
