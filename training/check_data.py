# -*- coding: utf-8 -*-
import paramiko, json, statistics

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect('10.10.8.177', 22, 'root', 'kl123.a', timeout=30)

def run(cmd, timeout=120):
    i, o, e = c.exec_command(cmd, timeout=timeout)
    return o.read().decode('utf-8', errors='replace') + e.read().decode('utf-8', errors='replace')

# Check data quality - upload a small script
script = '''
import json, statistics
path = "/data/novel_v6_data/novel_v6.jsonl"
lens = []
instr_lens = []
empty_count = 0
samples = []
with open(path, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        try:
            d = json.loads(line)
            o = d.get("output", "")
            instr = d.get("instruction", "")
            lens.append(len(o))
            instr_lens.append(len(instr))
            if len(o) < 50:
                empty_count += 1
            if i < 3:
                samples.append(d)
        except Exception as ex:
            print(f"PARSE ERROR line {i}: {ex}")
print(f"count={len(lens)}")
print(f"output_len: mean={statistics.mean(lens):.0f}, median={statistics.median(lens):.0f}, p5={sorted(lens)[int(len(lens)*0.05)]}, p95={sorted(lens)[int(len(lens)*0.95)]}, max={max(lens)}, min={min(lens)}")
print(f"instr_len: mean={statistics.mean(instr_lens):.0f}, median={statistics.median(instr_lens):.0f}, max={max(instr_lens)}")
print(f"short_outputs(<50chars)={empty_count}")
for i, s in enumerate(samples):
    print(f"\\n--- sample {i} ---")
    print(f"instruction: {s.get('instruction','')[:100]}")
    print(f"output (first 200): {s.get('output','')[:200]}")
'''

sftp = c.open_sftp()
with sftp.file('/tmp/check_data.py', 'w') as f:
    f.write(script)
sftp.close()

print("=== DATA QUALITY CHECK ===")
print(run('python3 /tmp/check_data.py'))

# Also check the dataset_info.json to see how it's registered
print("=== DATASET_INFO ===")
print(run('cat /data/novel_v6_data/dataset_info.json'))

c.close()
