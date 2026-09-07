import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'
MODEL_PATH = '/data/output_v6_lf_merged'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

# Write test script to server
test_script = '''
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_PATH = "/data/output_v6_lf_merged"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
print(f"Model loaded on device: {next(model.parameters()).device}")

# Test prompts
prompts = [
    "写一段武侠小说的开头，主角是一个年轻剑客",
    "续写：夜色如墨，长安城的街道上空无一人。突然，",
]

for prompt in prompts:
    messages = [
        {"role": "system", "content": "你是一个优秀的小说创作助手，擅长创作生动的中文小说。"},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    print(f"\\n{'='*60}")
    print(f"Prompt: {prompt}")
    print(f"{'='*60}")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            repetition_penalty=1.05
        )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"Response: {response}")
    print()

print("\\n=== Test complete ===")
'''

sftp = c.open_sftp()
with sftp.open('/data/novel_v6_data/test_inference.py', 'w') as f:
    f.write(test_script)
print('Test script written')
sftp.close()

# Run test
launch_cmd = '''bash -c 'source /opt/v6_venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=0 && \
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
nohup python /data/novel_v6_data/test_inference.py > /data/novel_v6_data/test_output.log 2>&1 & \
echo TEST_PID=$!' '''

transport = c.get_transport()
chan = transport.open_session()
chan.exec_command(launch_cmd)
time.sleep(5)
if chan.recv_ready():
    print(chan.recv(4096).decode(errors='replace'))
chan.close()

print('Test launched, waiting 90s for model load + generation...')
time.sleep(90)

print('\n=== test_output.log ===')
i, o, e = c.exec_command('cat /data/novel_v6_data/test_output.log', timeout=30)
print(o.read().decode(errors='replace'))

i, o, e = c.exec_command('ps aux | grep test_inference | grep -v grep | wc -l', timeout=15)
print(f'Still running: {o.read().decode(errors="replace").strip()}')

c.close()
print('Done')
