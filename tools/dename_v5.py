"""
V5 数据生成 - 名字随机化策略
==============================
关键改进：
1. 不替换为 [主角] 占位符，而是替换为真实人名（从大池子随机选）
2. 同一个原始名字在同一段落内保持一致，但段落间随机变化
3. 保留风格特色术语：境界、丹药、法宝、宗门等
4. 数据增强：每段生成 2-3 个不同人名版本（数据量翻倍）
"""
import json, os, re, glob, random
from collections import Counter

DATA_DIR = r"D:\test\sft\xs"
OUTPUT = r"D:\test\sft\novel_v5_randomized.jsonl"

SURNAMES = set("赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮齐康伍余元卜顾孟平黄和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍虞万支柯管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚程嵇邢滑裴陆荣翁荀羊惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙叶幸司韶郜黎蓟薄印宿白怀蒲台从鄂索咸籍赖卓蔺屠蒙池乔阴胥能苍双闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍却璩桑桂濮牛寿通边扈燕冀郏浦尚农温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逮盍益桓")

# 名字第二三字常用字（生成自然中文名）
NAME_CHARS = (
    "天云风雨雷霆轩辰宇宙乾坤玄明暗光寒霜雪冰火炎焰阳月星"
    "河海洋江湖山岳峰岭原野林木枫梅松柏竹梧桐花草凡尘世间"
    "空虚无极阴阳大小高低长短青白朱玄紫赤红橙黄绿蓝靛粉灰"
    "金银铜铁钢锋利剑刀枪戟戈矛盾甲胄铠靖宁安康乐喜怒哀乐"
    "爱恨情仇生死轮回飞翔跃跳腾踏踩踢挥斩劈砍刺撩屠诛绝灭"
    "尽空净纯真假实虚妄痴狂迷醉醒悟道证破境登顶通玄入圣超凡"
    "脱俗逍遥自在洒脱不羁正邪善恶忠奸贤愚智蠢勇怯尘缘梦幻"
    "泡影水镜花迹形相态势气势风骨韵味意境感觉情怀心境神思魂"
    "魄精气神识灵性悟性记性念头想法见解眼光胸襟胆识气度风范"
    "雅韵清浊巧拙能否敏快慢徐疾骤忽然瞬间刹那永恒"
)

STYLE_INSTRUCTIONS = [
    "写一段武侠玄幻风格的小说片段：", "描写一个修仙世界的场景：",
    "写一段关于「{topic}」的故事：", "以仙侠文风写一段情节紧凑的文字：",
    "写一段具有东方玄幻色彩的小说内容：", "描写一段修炼突破的场景：",
    "写一段剑客对决的紧张片段：", "描写一个宗门日常的场景：",
    "写一段法宝争夺的场景：", "描写主角在秘境中的奇遇：",
    "写一段宗门论道的场景：", "描写一段渡劫飞升的画面：",
]
TOPICS = ["初入宗门","深山修炼","突破境界","意外奇遇","月下论剑","秘境探险","天劫降临",
          "剑气纵横","丹炉起火","剑道顿悟","古墓惊魂","轮回之路","九天之上","万剑归宗",
          "长河落日","修仙问道","斩妖除魔","逆天改命","快意恩仇","风云际会"]


def generate_name_pool(size=2000):
    """生成大量自然中文名"""
    pool = []
    surnames = list(SURNAMES)
    chars = list(NAME_CHARS)

    while len(pool) < size:
        surname = random.choice(surnames)
        # 70% 双字名，30% 单字名
        if random.random() < 0.7:
            name = surname + random.choice(chars) + random.choice(chars)
        else:
            name = surname + random.choice(chars)
        if name not in pool:
            pool.append(name)
    return pool


def extract_names_regex(text):
    """提取人名 - 使用上下文模式"""
    names = Counter()
    # 模式1: XXX说/道/笑道
    for m in re.finditer(r'([一-龥]{2,3})(?:说|道|笑道|问道|说道|喝道|怒道|叹道|冷声道|淡淡道|沉声道|大叫|惊呼)', text):
        name = m.group(1)
        if name[0] not in '这那天一几十说看连忽突':
            names[name] += 1
    # 模式2: XXX伸手/点头/转身
    for m in re.finditer(r'([一-龥]{2,3})(?:伸手|点头|转身|看去|微微一笑|心中一[惊凛喜怒])', text):
        name = m.group(1)
        if name[0] not in '这那天一看':
            names[name] += 1
    return names


def detect_top_names(text, min_count=15):
    """检测出现频率高的人名（这些是主要角色）"""
    candidates = extract_names_regex(text)
    detected = []
    for name, count in candidates.most_common(50):
        if count < min_count:
            break
        if len(name) < 2 or len(name) > 3:
            continue
        if name[0] not in SURNAMES:
            continue
        detected.append(name)
    return detected


def clean_and_chunk(text, chunk_size=600):
    """清洗并切分"""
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


def randomize_names_in_chunk(chunk, source_names, name_pool):
    """
    在一个chunk内，把源人名替换为随机选的池中人名。
    同一个原始人名 → 同一个新人名（chunk 内一致）
    """
    # 为这个 chunk 中出现的每个源人名分配一个新名字
    chunk_names_present = [n for n in source_names if n in chunk]
    if not chunk_names_present:
        return chunk, {}

    name_map = {}
    used = set()
    for orig in chunk_names_present:
        # 从池中选一个未使用的名字
        for _ in range(20):
            candidate = random.choice(name_pool)
            if candidate not in used:
                name_map[orig] = candidate
                used.add(candidate)
                break
        else:
            name_map[orig] = random.choice(name_pool)

    # 长度从长到短替换（避免短的吃掉长的）
    result = chunk
    for orig in sorted(name_map, key=len, reverse=True):
        result = result.replace(orig, name_map[orig])

    return result, name_map


def main():
    random.seed(2026)
    files = glob.glob(os.path.join(DATA_DIR, '*.txt'))
    print(f"处理 {len(files)} 本小说...")

    # 生成大人名池
    print("\n生成人名池...")
    name_pool = generate_name_pool(2000)
    print(f"  人名池大小: {len(name_pool)}")
    print(f"  示例: {name_pool[:10]}")

    # 阶段1: 提取每本书的高频人名
    print("\n阶段1: 提取每本书的主要角色...")
    book_names = {}
    for fp in sorted(files):
        name = os.path.basename(fp)[:-4]
        with open(fp, 'r', encoding='gb18030', errors='replace') as f:
            text = f.read()
        names = detect_top_names(text, min_count=15)
        book_names[fp] = names
        print(f"  {name}: 检测到 {len(names)} 个主要角色")
        if names[:5]:
            print(f"    Top 5: {names[:5]}")

    # 阶段2: 生成随机化数据（每个 chunk 生成 2 个版本，数据量翻倍）
    print("\n阶段2: 生成随机化训练数据...")
    all_samples = []
    AUGMENT_TIMES = 2  # 每段生成2个不同人名版本

    for fp in sorted(files):
        name = os.path.basename(fp)[:-4]
        with open(fp, 'r', encoding='gb18030', errors='replace') as f:
            text = f.read()
        source_names = book_names[fp]
        chunks = clean_and_chunk(text)

        n_with_names = 0
        n_total = 0
        for chunk in chunks:
            # 检查这个 chunk 是否包含主要角色
            if not any(sn in chunk for sn in source_names):
                continue

            # 生成 AUGMENT_TIMES 个不同人名版本
            for _ in range(AUGMENT_TIMES):
                randomized, name_map = randomize_names_in_chunk(chunk, source_names, name_pool)
                if not name_map:
                    continue

                inst = random.choice(STYLE_INSTRUCTIONS)
                if '{topic}' in inst:
                    inst = inst.format(topic=random.choice(TOPICS))

                all_samples.append({
                    "instruction": inst,
                    "output": randomized
                })
                n_with_names += 1
            n_total += 1

        print(f"  {name}: {n_total} chunks 处理 → {n_with_names} 训练样本")

    random.shuffle(all_samples)

    # 去重（基于内容前60字符）
    seen = set()
    deduped = []
    for s in all_samples:
        k = s['output'][:60]
        if k not in seen:
            seen.add(k)
            deduped.append(s)

    print(f"\n总样本: {len(all_samples)} → 去重后: {len(deduped)}")

    with open(OUTPUT, 'w', encoding='utf-8') as f:
        for s in deduped:
            f.write(json.dumps(s, ensure_ascii=False) + '\n')

    size_mb = os.path.getsize(OUTPUT) / 1024 / 1024
    print(f"\n已写入: {OUTPUT} ({size_mb:.1f}MB)")

    # 显示样本
    print("\n=== 样本预览 ===")
    for s in random.sample(deduped, min(3, len(deduped))):
        print(f"\n[{s['instruction'][:50]}...]")
        print(s['output'][:200])
        print("...")


if __name__ == '__main__':
    main()
