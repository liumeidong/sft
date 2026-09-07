import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

def run(cmd, timeout=300):
    print(f'$ {cmd}')
    i, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors='replace')
    err = e.read().decode(errors='replace')
    if out.strip():
        print(out.strip()[-2000:])
    if err.strip():
        print('STDERR:', err.strip()[-2000:])
    return out, err

# Step 1: Downgrade transformers to 4.55.4
print('\n=== Step 1: Downgrade transformers ===')
run('source /opt/v6_venv/bin/activate && pip install "transformers==4.55.4" -q 2>&1 | tail -5', timeout=600)
run('source /opt/v6_venv/bin/activate && python -c "import transformers; print(transformers.__version__)"', timeout=30)

# Step 2: Create smoke test config
print('\n=== Step 2: Create smoke test config ===')
smoke_config = """### model
model_name_or_path: /data/models/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master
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
print('Smoke config written')
sftp.close()

# Verify config
run('head -5 /data/novel_v6_data/smoke_config.yaml')

c.close()
print('\nDone - ready for smoke test')
