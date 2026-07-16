# Qwen3.5-9B 灏忚椋庢牸寰皟涓庨儴缃?鈥?瀹屾暣鎶€鏈枃妗?
> 鏈枃妗ｈ褰曚簡浣跨敤 Qwen3.5-9B锛圦wen/Qwen3.5-9B锛夎繘琛屽皬璇村垱浣滈鏍煎井璋冪殑瀹屾暣娴佺▼銆侀亣鍒扮殑闂鍙婅В鍐虫柟妗堛€?
---

## 鐩綍

1. [鐜涓庣‖浠禲(#1-鐜涓庣‖浠?
2. [鏂规璁捐](#2-鏂规璁捐)
3. [鏁版嵁鍑嗗](#3-鏁版嵁鍑嗗)
4. [绗竴鐗堣缁冿紙绾枃鏈画鍐欙級](#4-绗竴鐗堣缁冪函鏂囨湰缁啓)
5. [闂姹囨€讳笌瑙ｅ喅](#5-闂姹囨€讳笌瑙ｅ喅)
6. [妯″瀷閮ㄧ讲](#6-妯″瀷閮ㄧ讲)
7. [绗簩鐗堣缁冿紙鎸囦护鏍煎紡路鎶楄繃鎷熷悎锛塢(#7-绗簩鐗堣缁冩寚浠ゆ牸寮忔姉杩囨嫙鍚?
8. [浣跨敤鎸囧崡](#8-浣跨敤鎸囧崡)
9. [鎬荤粨涓庡缓璁甝(#9-鎬荤粨涓庡缓璁?

---

## 1. 鐜涓庣‖浠?
### 璁粌鏈嶅姟鍣紙10.10.8.177锛?
| 缁勪欢 | 瑙勬牸 |
|------|------|
| GPU | 3脳 NVIDIA RTX 3080 Ti (12GB脳3 = 36GB) |
| CPU | 8 vCPU (Intel Xeon Gold 6130) |
| 鍐呭瓨 | 31GB |
| 绯荤粺鐩?| 100GB |
| 鏁版嵁鐩?| 300GB (/data) |
| OS | Rocky Linux 8.10 |
| CUDA | Driver 13.2 |
| Python | 3.13 (Miniconda 鈫?/opt/sft-venv) |

### 閮ㄧ讲鏈嶅姟鍣紙192.168.2.149锛?
| 缁勪欢 | 瑙勬牸 |
|------|------|
| GPU | 1脳 NVIDIA RTX 2080 Ti (11GB) |
| CPU | 8 vCPU |
| 鍐呭瓨 | 31GB |
| OS | Rocky Linux 8.10 |
| CUDA | Driver 535 (CUDA 12.2) |
| Python | 3.11 |

---

## 2. 鏂规璁捐

### 妯″瀷閫夊瀷

閫夌敤 **Qwen/Qwen3.5-9B**锛圓pache 2.0 鍗忚锛夛紝鐞嗙敱锛?- 9B 鍙傛暟閲忛€備腑锛岄€傚悎 12GB 娑堣垂绾ф樉鍗?- 鍘熺敓鏀寔 262K 涓婁笅鏂?- 涓枃鑳藉姏椤剁骇
- 鐙壒鐨?Gated DeltaNet + MoE 娣峰悎鏋舵瀯

> 鈿狅笍 Qwen3.5-9B 涓嶆槸鏍囧噯 Transformer锛屽寘鍚?Gated DeltaNet 灞?+ MoE锛屽寰皟妗嗘灦鏈変竴瀹氬吋瀹规€ц姹傘€?
### 寰皟鏂规硶锛歈LoRA

| 鏂规 | 鏄惧瓨闇€姹?| 鍗曞崱 12GB | 澶囨敞 |
|------|:---:|:---:|------|
| 鍏ㄩ噺寰皟 (BF16) | ~60GB | 鉂?| 涓嶅彲鑳?|
| LoRA (BF16) | ~22GB | 鉂?| 鍕夊己涓嶅 |
| **QLoRA (4-bit)** | ~8-10GB | 鉁?| 鍞竴鍙鏂规 |

QLoRA 鍏抽敭閰嶇疆锛?- 4-bit NormalFloat 閲忓寲 + 鍙岄噸閲忓寲
- BF16 璁＄畻绮惧害
- 8-bit AdamW 浼樺寲鍣?
### 璁粌妗嗘灦

- **PyTorch 2.6.0+cu124** 鈥?CUDA 12.4 缂栬瘧锛屽墠鍚戝吋瀹归┍鍔?535+
- **Transformers 5.9.0** 鈥?鍘熺敓鏀寔 Qwen3_5 鏋舵瀯
- **PEFT 0.19.1** 鈥?LoRA 娉ㄥ叆
- **BitsAndBytes 0.49.2** 鈥?4-bit 閲忓寲
- **torchrun DDP** 鈥?澶氬崱鍒嗗竷寮忚缁?- ~~DeepSpeed~~ 鈥?鍥?CUDA toolkit 缂哄け鏃犳硶浣跨敤

### LoRA 閰嶇疆

#### V1锛堝唴瀹硅蹇嗭紝宸插純鐢級

| 鍙傛暟 | 鍊?|
|------|:---:|
| rank | 64 |
| alpha | 128 |
| dropout | 0.05 |
| 鐩爣妯″潡 | all-linear |
| 鍙缁冨弬鏁?| 116M (1.28%) |

#### V2锛堥鏍艰縼绉伙紝褰撳墠鎺ㄨ崘锛?
| 鍙傛暟 | 鍊?|
|------|:---:|
| rank | 16 |
| alpha | 32 |
| dropout | 0.1 |
| 鐩爣妯″潡 | q_proj, v_proj, k_proj, o_proj, gate_proj, up_proj, down_proj |
| 鍙缁冨弬鏁?| ~30M (0.33%) |

> **鍏抽敭鍙樺寲**: V2 闄嶄綆 rank 浠ュ噺灏戣繃鎷熷悎/璁板繂鍖栵紝鎻愰珮 dropout 澧炲姞娉涘寲銆?
---

## 3. 鏁版嵁鍑嗗

### 璁粌鏁版嵁

5 鏈畢鐚腑鏂囩綉缁滃皬璇达紙GBK 缂栫爜锛夛細

| 涔﹀悕 | 澶у皬 | 绔犺妭鏁?|
|------|------|:---:|
| 鐗х璁?| 12.5MB | 1,051 |
| 甯濆皧 | 11.5MB | 1,630 |
| 浜洪亾鑷冲皧 | 10.4MB | 1,507 |
| 涓存笂琛?| 7.3MB | 961 |
| 鐙澶╀笅 | 7.0MB | 1,834 |

**澶勭悊娴佺▼**锛?
1. **缂栫爜妫€娴嬩笌缁熶竴**: 鍏ㄩ儴杞负 UTF-8
2. **澶村熬娓呯悊**: 绉婚櫎缃戠珯 URL銆佸箍鍛娿€佸垎闅旂
3. **鍒嗙珷**: 鎸?`绗琗绔燻 姝ｅ垯鍖归厤
4. **鍒囧潡**: 姣?800 瀛楃涓轰竴娈碉紙~400 tokens锛?5. **鍘婚噸**: 鎸夐鍙ュ搱甯屽幓閲?
### V1 鏁版嵁鏍煎紡锛堢函鏂囨湰缁啓锛夆殸锔?瀵艰嚧杩囨嫙鍚?
```jsonl
{"text": "绗竴绔?绌胯秺\n\n鏋楅€哥潄寮€鐪肩殑鏃跺€欙紝鍙戠幇鑷繁韬哄湪涓€寮犻檶鐢熺殑搴婁笂銆傚ぉ绐楅€忚繘寰急鐨勬櫒鍏?.."}
```

### V2 鏁版嵁鏍煎紡锛堟寚浠ゆ牸寮忥級鉁?鎺ㄨ崘

```jsonl
{"instruction": "浠ヤ粰渚犲皬璇寸殑鏂囬鍐欎竴娈垫儏鑺傦細", "output": "缇ゅ北璧蜂紡锛岄浘姘旇琚呭崌璧?.."}
{"instruction": "鍐欎竴娈靛叧浜庛€屽垵鍏ュ畻闂ㄣ€嶇殑鏁呬簨锛?, "output": "绉︾墽韪忓叆灞遍棬鐨勯偅涓€鍒?.."}
```

**V2 鎸囦护绛栫暐**锛?- 50% 閫氱敤椋庢牸鎸囦护 + 50% 涓婚绫绘寚浠?- 闅忔満浠?16 绉嶉鏍兼ā鏉?+ 35 涓鏍锋€т富棰樹腑鎶藉彇
- 閬垮厤鎸囦护涓庤緭鍑轰箣闂村舰鎴愬浐瀹氭ā寮?
---

## 4. 绗竴鐗堣缁冿紙绾枃鏈画鍐欙級

### 璁粌閰嶇疆

```bash
Model: Qwen3.5-9B (4-bit QLoRA)
Data: 21,495 chunks (绾枃鏈?
Max Length: 512
Epochs: 3
Batch Size: 1 脳 3 GPUs 脳 3 grad_acc
Effective Batch: 9
LR: 2e-4, Cosine, Warmup: 200
Total Steps: 6,807
```

### 璁粌鍘嗙▼

| 闃舵 | 鍗℃暟 | 姝ユ暟 | Loss | 璇存槑 |
|------|:---:|------|------|------|
| 鍒濆 | 1 GPU | 0-2000 | 3.43鈫?.64 | 璺戦€氬崟鍗?|
| 鍙屽崱灏濊瘯 | 2 GPU | 鈥?| 鈥?| NCCL 宕╂簝 (鍐呮牳 4.18) |
| 浠?2000 缁 | 1 GPU | 2000-3500 | 2.64鈫?.20 | 鍗曞崱绋冲畾 |
| 鍗囩骇涓夊崱 | 3 GPU | 3000-6807 | 2.20鈫?.63 | 鏈€缁堟敹鏁?|

**鏈€缁堟晥鏋?*: Loss 浠?3.43 闄嶈嚦 1.63 (鈫?2.5%)

### V1 鐨勯棶棰?
璁粌瀹屾垚鍚庢祴璇曞彂鐜帮細
- **璁颁綇浜嗚缁冩暟鎹腑鐨勪汉鍚?鍦板悕**锛堝锛氱Е鐗с€佹灄閫搞€佸徃濠嗗﹩绛夛級
- **鐩爣闇€姹?*: 妯′豢鍐欎綔椋庢牸锛岃€岄潪璁板繂灏忚鍐呭

**鏍瑰洜鍒嗘瀽**锛?1. 3 epochs 杩囧 鈫?杩囧害鎷熷悎
2. LoRA r=64 瀹归噺杩囧ぇ 鈫?鏈夎冻澶熷弬鏁拌浣忎笓鏈夊悕璇?3. 绾枃鏈牸寮?鈫?妯″瀷瀛﹀埌鐨勫氨鏄?棰勬祴涓嬩竴涓?token"锛岃嚜鐒朵細杈撳嚭璁粌鏁版嵁涓殑鍐呭
4. 鏁版嵁閲忓皬锛?1K chunks锛壝?鏉ユ簮鏈夐檺锛? 鏈悓涓€浣滆€呯殑灏忚锛?
---

## 5. 闂姹囨€讳笌瑙ｅ喅

### 5.1 鐜闂

| 闂 | 鍘熷洜 | 瑙ｅ喅鏂规 |
|------|------|---------|
| Conda 26.x ToS 閿欒 | 鏂扮増 conda 闇€瑕佹帴鍙楁湇鍔℃潯娆?| 鏀圭敤 `python -m venv` |
| DeepSpeed 瀹夎澶辫触 | 缂哄皯 CUDA toolkit (nvcc) | 浣跨敤 torchrun DDP 鏇夸唬 |
| pip 涓嬭浇瓒呮椂 | 缃戠粶涓嶇ǔ瀹?| 閰嶇疆 HTTP 浠ｇ悊 `10.10.1.39:7897` |

### 5.2 璁粌闂

| 闂 | 鍘熷洜 | 瑙ｅ喅鏂规 |
|------|------|---------|
| OOM on 12GB GPU | vocab=248K, logits 杩囧ぇ | max_length=512, QLoRA 4-bit |
| Trainer tokenizer arg 閿欒 | Transformers 5.x API 鍙樻洿 | 绉婚櫎 `tokenizer=` 鍙傛暟 |
| labels 鏍煎紡閿欒 | 宓屽灞傜骇闂 | 浣跨敤 DataCollatorForLanguageModeling |
| OOM at loss computation | logits.float() 鍗犵敤杩囧ぇ | max_length 512 + 鍗曞崱 |
| device_map 涓嶆媶鍒?| bitsandbytes 4-bit 涓嶆敮鎸佸鍗℃媶鍒?| 浣跨敤 DDP锛屾瘡鍗″姞杞界嫭绔嬫ā鍨?|

### 5.3 NCCL / GPU 闂

| 闂 | 鐥囩姸 | 鍘熷洜 | 瑙ｅ喅鏂规 |
|------|------|------|---------|
| NCCL 宕╂簝 (鍙屽崱) | SIGABRT, ncclCommWatchdog | 鍐呮牳 4.18 < NCCL 瑕佹眰鐨?5.5.0 | 鍒囨崲鍗曞崱 鈫?鏈€缁堝垏鎹笁鍗?|
| NCCL 鍐嶆宕╂簝 (涓夊崱) | CUDA error: unspecified launch failure | 鍚屼笂锛屽唴鏍哥増鏈鑷村 GPU 閫氫俊涓嶇ǔ瀹?| 鍗曞崱缁鍒?checkpoing-2000 |
| GPU 0 "Unknown Error" | NCCL 宕╂簝鍚庨┍鍔ㄧ姸鎬佹崯鍧?| PCI 璁惧娈嬬暀 | `echo 1 > /sys/bus/pci/.../remove` + 閲嶅惎 |
| fish-speech 鍗犵敤 GPU 0 | Docker 瀹瑰櫒杩愯 | 鑷姩鍚姩鐨勬湇鍔?| `docker stop fish-speech` |

### 5.4 閮ㄧ讲闂

| 闂 | 鍘熷洜 | 瑙ｅ喅鏂规 |
|------|------|---------|
| `qwen3_5` 鏋舵瀯涓嶈瘑鍒?| transformers 4.57 涓嶆敮鎸?Qwen3.5 | 鍗囩骇鍒?5.9.0+ |
| transformers 5.x 闇€ Python 3.10+ | Python 3.9 澶棫 | 瀹夎 Python 3.11 |
| torch 2.12 涓嶅吋瀹?CUDA 12.0 | CUDA 椹卞姩 535 澶棫 | 闄嶇骇鍒?torch 2.6.0+cu124 |
| torch 2.6 瀹夎澶辫触 | typing-extensions 渚濊禆鍐茬獊 | `--no-deps` 瀹夎 + 鎵嬪姩琛ヤ緷璧?|
| transformers 5.10.1 + torch 2.5.1 | `float8_e8m0fnu` 灞炴€х己澶?| 鐗堟湰瀵归綈 transformers 5.9.0 |
| ModelScope 缂?Python 妯″瀷鏂囦欢 | modelscope 涓嶅惈 modeling_*.py | 鎹㈢敤 huggingface_hub 涓嬭浇 |
| `device_map="auto"` 瀵艰嚧 OOM | 澶?DDP worker 鎶㈠悓涓€ GPU | 鏀逛负 `device_map={"": local_rank}` |

### 5.5 杩囨嫙鍚堥棶棰?
| 闂 | 鍘熷洜 | 瑙ｅ喅鏂规 |
|------|------|---------|
| 杈撳嚭鍖呭惈璁粌鏁版嵁涓撴湁鍚嶈瘝 | LoRA r=64 + 3 epochs | V2: r=16 + 1 epoch + 鎸囦护鏍煎紡 |
| 妯″瀷璁板繂鑰岄潪瀛︿範椋庢牸 | 绾枃鏈画鍐欐牸寮?| V2: 澶氭牱鍖栨寚浠?+ 涓婚妯℃澘 |

---

## 6. 妯″瀷閮ㄧ讲

### 6.1 V1 閮ㄧ讲鏋舵瀯

```
璁粌鏈嶅姟鍣?(10.10.8.177)                    閮ㄧ讲鏈嶅姟鍣?(192.168.2.149)
鈹屸攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?                   鈹屸攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?鈹? /data/output/       鈹? 鈹€鈹€SCP鈹€鈹€>           鈹? /data/model/        鈹?鈹? adapter_model.bin   鈹? (445MB)            鈹? adapter_model.bin   鈹?鈹? adapter_config.json 鈹?                   鈹? demo.py             鈹?鈹斺攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?                   鈹? webdemo.py          鈹?                                           鈹? Qwen3.5-9B/ (19GB) 鈹?                                           鈹斺攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?                                                   鈹?                                          FastAPI + Uvicorn
                                                   鈹斺攢鈹€ :8080
```

### 6.2 鎺ㄧ悊鐜

```bash
# 瀹夎渚濊禆 (Python 3.11)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==5.9.0 peft bitsandbytes fastapi uvicorn

# 鍚姩鏈嶅姟
tmux new-session -d -s novel 'python3.11 /data/model/webdemo.py'
```

### 6.3 API 鎺ュ彛

**鍋ュ悍妫€鏌?*:
```bash
curl http://192.168.2.149:8080/health
# {"ok":true,"model":"Qwen3.5-9B + Novel Style LoRA"}
```

**鐢熸垚鏂囨湰**:
```bash
curl -X POST http://192.168.2.149:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "prompt": "绗竴绔?绌胯秺\n\n",
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 0.92,
    "top_k": 60,
    "repetition_penalty": 1.15
  }'
```

### 6.4 鐢熸垚鍙傛暟璇存槑

| 鍙傛暟 | 鎺ㄨ崘鍊?| 璇存槑 |
|------|:---:|------|
| temperature | 0.8-1.2 | 瓒婇珮瓒婇殢鏈猴紝瓒婁綆瓒婄‘瀹?|
| top_p | 0.9-0.95 | nucleus sampling |
| top_k | 50-60 | 闄愬埗鍊欓€?token 鏁?|
| repetition_penalty | 1.1-1.2 | 鎶戝埗閲嶅 |
| no_repeat_ngram_size | 3 | 绂佹 3-gram 閲嶅 |

---

## 7. 绗簩鐗堣缁冿紙鎸囦护鏍煎紡路鎶楄繃鎷熷悎锛?
### 鏀硅繘瑕佺偣

| 缁村害 | V1 | V2 |
|------|-----|-----|
| 鏁版嵁鏍煎紡 | 绾枃鏈画鍐?| 鎸囦护-杈撳嚭瀵?|
| LoRA rank | 64 | 16 |
| LoRA alpha | 128 | 32 |
| Dropout | 0.05 | 0.10 |
| Epochs | 3 | 1 |
| 瀛︿範鐜?| 2e-4 | 1e-4 |
| 鏍锋湰鏁?| 21,495 | 30,351 |
| 鏁版嵁澶氭牱鎬?| 浣庯紙5 鏈悓涓€浣滆€咃級 | 楂橈紙16 绉嶆寚浠?脳 35 绉嶄富棰橈級 |

### 璁粌閰嶇疆

```bash
Model: Qwen3.5-9B (4-bit QLoRA)
Data: 30,351 instruction-output pairs
Max Length: 768
Epochs: 1
Batch Size: 1 脳 3 GPUs 脳 4 grad_acc
Effective Batch: 12
LR: 1e-4, Cosine, Warmup: 100
Total Steps: 2,454
Estimated Time: ~9.5 hours
```

### 杩涘害锛堟埅鑷虫枃妗ｆ挵鍐欐椂锛?
| 鎸囨爣 | 鍊?|
|------|------|
| 褰撳墠姝ユ暟 | ~430/2,454 (17.5%) |
| Loss | 2.75 鈫?2.65锛堟寔缁笅闄嶏級 |
| 棰勮瀹屾垚 | ~11 灏忔椂 |

---

## 8. 浣跨敤鎸囧崡

### 8.1 鍛戒护琛屾帹鐞?
```bash
ssh root@192.168.2.149
python3.11 /data/model/demo.py "绗竴绔?绌胯秺"
```

### 8.2 Python 浠ｇ爜鎺ㄧ悊

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL_PATH = "/data/model/Qwen3.5-9B/Qwen/Qwen3___5-9B"
ADAPTER_PATH = "/data/model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, trust_remote_code=True, dtype=torch.bfloat16,
    device_map="auto",
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16),
)
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()

prompt = "绗竴绔?绌胯秺\n\n"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs, max_new_tokens=512,
    temperature=1.0, top_p=0.9, top_k=60,
    repetition_penalty=1.15, do_sample=True,
    no_repeat_ngram_size=3,
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### 8.3 鏈嶅姟绠＄悊

```bash
# 鏌ョ湅鏃ュ織
tmux attach -t novel

# 閲嶅惎鏈嶅姟
tmux kill-session -t novel
tmux new-session -d -s novel 'python3.11 /data/model/webdemo.py'

# 妫€鏌?GPU
nvidia-smi
```

### 8.4 鍏抽敭鏂囦欢璺緞

| 鏈嶅姟鍣?| 璺緞 | 璇存槑 |
|------|------|------|
| 10.10.8.177 | `/data/models/Qwen3.5-9B/` | 鍩哄骇妯″瀷 (19GB) |
| 10.10.8.177 | `/data/output/adapter_model.safetensors` | V1 LoRA (445MB) |
| 10.10.8.177 | `/data/output_v2/` | V2 LoRA (璁粌涓? |
| 10.10.8.177 | `/data/novel_instruct.jsonl` | V2 璁粌鏁版嵁 (71MB) |
| 10.10.8.177 | `/data/train_v2.py` | V2 璁粌鑴氭湰 |
| 192.168.2.149 | `/data/model/adapter_model.safetensors` | 閮ㄧ讲鐨?LoRA |
| 192.168.2.149 | `/data/model/webdemo_v2.py` | Web API 鏈嶅姟 |
| 192.168.2.149 | `/data/model/demo.py` | CLI Demo |

---

## 9. 鎬荤粨涓庡缓璁?
### 鍏抽敭缁忛獙

1. **QLoRA 鏄?12GB 鏄惧崱鐨勫敮涓€鍙鏂规** 鈥?鍏ㄩ噺寰皟鏄惧瓨闇€姹傛槸 QLoRA 鐨?6-8 鍊?2. **鍐呮牳鐗堟湰鑷冲叧閲嶈** 鈥?NCCL 澶?GPU 閫氫俊鍦?4.18 鍐呮牳涓嶇ǔ瀹氾紝寤鸿 5.5+ 鎴栦娇鐢ㄥ崟鍗?3. **杩囨嫙鍚堟槸鐪熷疄闂** 鈥?闄嶄綆 rank銆佸噺灏?epoch銆佸鍔犳暟鎹鏍锋€ф槸鍏抽敭
4. **鎸囦护鏍煎紡浼樹簬绾枃鏈?* 鈥?瀵逛簬椋庢牸杩佺Щ浠诲姟锛屾寚浠ゆ牸寮忚妯″瀷瀛︿範"鐞嗚В闇€姹傗啋鐢熸垚椋庢牸"鑰岄潪"璁颁綇鏂囨湰鈫掔画鍐?
5. **鐗堟湰瀵归綈鑷冲叧閲嶈** 鈥?transformers/torch/CUDA 椹卞姩鐨勭増鏈摼蹇呴』鍖归厤
6. **妯″瀷鏂囦欢涓嬭浇** 鈥?ModelScope 鍙兘缂?Python 妯″瀷鏂囦欢锛宧uggingface_hub 鏇村畬鏁?
### 鎺ㄨ崘鐨勬渶浣冲疄璺?
| 鍦烘櫙 | 鎺ㄨ崘鍙傛暟 |
|------|---------|
| 椋庢牸杩佺Щ锛堝皯閲忔暟鎹級 | r=16, alpha=32, dropout=0.1, 1 epoch |
| 鎸囦护寰皟 | r=32-64, alpha=64-128, dropout=0.05, 1-2 epochs |
| 棰嗗煙鐭ヨ瘑娉ㄥ叆 | r=64, alpha=128, 2-3 epochs锛堟敞鎰忚繃鎷熷悎椋庨櫓锛?|

### 鍚庣画鏀硅繘鏂瑰悜

1. 鍦ㄨ缁冩暟鎹腑娣峰叆閫氱敤鍐欎綔鏁版嵁锛岄檷浣庡鐗瑰畾浣滆€呯殑渚濊禆
2. 浣跨敤 DPO (Direct Preference Optimization) 杩涜浜虹被鍋忓ソ瀵归綈
3. 鍗囩骇鍐呮牳鍒?5.5+ 浠ヨ幏寰楃ǔ瀹氱殑澶?GPU NCCL 閫氫俊
4. 鑰冭檻浣跨敤 vLLM 杩涜鐢熶骇绾ф帹鐞嗛儴缃诧紙鏀寔 Qwen3.5 MTP 鍔犻€燂級

---

> 鏂囨。鐢熸垚鏃堕棿锛?026-06-04
> 璁粌鐘舵€侊細V2 璁粌杩涜涓紙~430/2454 姝ワ級
