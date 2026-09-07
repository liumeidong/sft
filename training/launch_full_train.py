import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

# Clear old output
def run(cmd, timeout=30):
    i, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors='replace')
    err = e.read().decode(errors='replace')
    return out, err

# Clear old training output to start fresh
run('rm -rf /data/output_v6_lf/* 2>/dev/null; mkdir -p /data/output_v6_lf')
print('Cleared output dir')

# Launch full training with 3 GPUs
launch_cmd = '''bash -c 'cd /data/novel_v6_data && \
source /opt/v6_venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=0,2,3 && \
export NPROC_PER_NODE=3 && \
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

print('Full training launched, waiting 120s for init...')
time.sleep(120)

# Check progress
out, _ = run('tail -50 /data/novel_v6_data/full_train.log')
print('=== full_train.log (tail) ===')
print(out)

out, _ = run('ps aux | grep llamafactory | grep -v grep | wc -l')
print(f'Processes: {out.strip()}')

out, _ = run('nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits')
print(f'GPU memory:\n{out}')

c.close()
print('Done - training is running')
