import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'
MODEL_PATH = '/data/models/models/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

def run(cmd, timeout=300):
    print(f'$ {cmd[:150]}')
    i, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors='replace')
    err = e.read().decode(errors='replace')
    if out.strip():
        print(out.strip()[-2000:])
    if err.strip():
        print('STDERR:', err.strip()[-1000:])
    return out

# Write smoke config with 3B model
smoke_config = f"""### model
model_name_or_path: {MODEL_PATH}
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
quantization_bit: 4
quantization_method: nf4
double_quantization: true

### data
dataset: novel_v6
dataset_dir: /data/novel_v6_data
template: qwen
cutoff_len: 384
max_samples: 200
preprocessing_num_workers: 4
overwrite_cache: true

### lora
lora_rank: 8
lora_alpha: 16
lora_dropout: 0.2
lora_target: q_proj,v_proj,k_proj,o_proj

### training
output_dir: /data/output_v6_smoke
logging_steps: 5
save_strategy: 'no'
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 4
learning_rate: 1e-5
lr_scheduler_type: cosine
warmup_ratio: 0.03
weight_decay: 0.01
bf16: true
optim: adamw_torch
dataloader_num_workers: 0

### eval
val_size: 0.05
eval_strategy: steps
eval_steps: 50
per_device_eval_batch_size: 1

### monitor
report_to: none
seed: 42
"""

sftp = c.open_sftp()
with sftp.open('/data/novel_v6_data/smoke_config.yaml', 'w') as f:
    f.write(smoke_config)
print('Smoke config written with 3B model')
sftp.close()

run('head -3 /data/novel_v6_data/smoke_config.yaml')

# Launch smoke test
print('\n=== Launching smoke test (3B model, single GPU) ===')
cmd = f'''cd /data/novel_v6_data && \
source /opt/v6_venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=0 && \
export NPROC_PER_NODE=1 && \
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
nohup llamafactory-cli train smoke_config.yaml > /data/novel_v6_data/smoke6.log 2>&1 & \
echo "PID=$!"'''
run(cmd, timeout=30)

# Wait for initialization
print('\nWaiting 90s for model loading + training start...')
time.sleep(90)

run('tail -40 /data/novel_v6_data/smoke6.log', timeout=30)
run('ps aux | grep llamafactory | grep -v grep | wc -l', timeout=30)
run('nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits', timeout=30)

c.close()
print('\nDone')
