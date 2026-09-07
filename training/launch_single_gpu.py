import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'
MODEL_PATH = '/data/models/models/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

def run(cmd, timeout=30):
    i, o, e = c.exec_command(cmd, timeout=timeout)
    return o.read().decode(errors='replace')

# Write full training config for single GPU with larger batch
full_config = f"""### model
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
max_samples: 56794
preprocessing_num_workers: 8
overwrite_cache: true

### lora
lora_rank: 8
lora_alpha: 16
lora_dropout: 0.2
lora_target: q_proj,v_proj,k_proj,o_proj

### training
output_dir: /data/output_v6_lf
overwrite_output_dir: true
logging_steps: 50
save_steps: 1000
save_strategy: steps
save_total_limit: 3
load_best_model_at_end: true
metric_for_best_model: eval_loss
greater_is_better: false

num_train_epochs: 1.5
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 1e-5
lr_scheduler_type: cosine
warmup_ratio: 0.03
weight_decay: 0.01
bf16: true
optim: adamw_torch
dataloader_num_workers: 2

### eval
val_size: 0.03
eval_strategy: steps
eval_steps: 1000
per_device_eval_batch_size: 2

### monitor
report_to: tensorboard
run_name: novel_v6_lora_3b
seed: 42
"""

sftp = c.open_sftp()
with sftp.open('/data/novel_v6_data/llama_factory_config.yaml', 'w') as f:
    f.write(full_config)
print('Full single-GPU config written (batch_size=2, grad_accum=8)')
sftp.close()

# Clear old output
run('rm -rf /data/output_v6_lf/* 2>/dev/null; mkdir -p /data/output_v6_lf')
print('Cleared output dir')

# Launch full training on single GPU
launch_cmd = '''bash -c 'cd /data/novel_v6_data && \
source /opt/v6_venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=0 && \
export NPROC_PER_NODE=1 && \
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
nohup llamafactory-cli train llama_factory_config.yaml > /data/novel_v6_data/full_train.log 2>&1 & \
echo LAUNCHED_PID=$!' '''

transport = c.get_transport()
chan = transport.open_session()
chan.exec_command(launch_cmd)
time.sleep(5)
if chan.recv_ready():
    print(chan.recv(4096).decode(errors='replace'))
chan.close()

print('Full training launched on single GPU, waiting 120s...')
time.sleep(120)

print('=== full_train.log (tail) ===')
print(run('tail -40 /data/novel_v6_data/full_train.log'))
print(f'Processes: {run("ps aux | grep llamafactory | grep -v grep | wc -l").strip()}')
print(f'GPU memory:\n{run("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits")}')

c.close()
print('Done')
