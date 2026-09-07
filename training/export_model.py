import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'
MODEL_PATH = '/data/models/models/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master'
ADAPTER_PATH = '/data/output_v6_lf'
EXPORT_DIR = '/data/output_v6_lf_merged'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

def run(cmd, timeout=300):
    print(f'$ {cmd[:120]}')
    i, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors='replace')
    err = e.read().decode(errors='replace')
    if out.strip():
        print(out.strip()[-2000:])
    if err.strip():
        print('STDERR:', err.strip()[-1500:])
    return out

# Export/merge LoRA adapter with base model
export_cmd = f'''bash -c 'source /opt/v6_venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=0 && \
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
nohup llamafactory-cli export \
    --model_name_or_path {MODEL_PATH} \
    --adapter_name_or_path {ADAPTER_PATH} \
    --template qwen \
    --export_dir {EXPORT_DIR} \
    --export_quantization_bit 4 \
    --trust_remote_code > /data/novel_v6_data/export.log 2>&1 & \
echo EXPORT_PID=$!' '''

transport = c.get_transport()
chan = transport.open_session()
chan.exec_command(export_cmd)
time.sleep(5)
if chan.recv_ready():
    print(chan.recv(4096).decode(errors='replace'))
chan.close()

print('Export launched, waiting 120s...')
time.sleep(120)

print('\n=== export.log ===')
run('tail -30 /data/novel_v6_data/export.log')
run('ps aux | grep llamafactory | grep -v grep | wc -l')
run(f'ls -la {EXPORT_DIR}/ 2>/dev/null | head -10')

c.close()
print('Done')
