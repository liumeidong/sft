import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

# Run smoke test in background, redirect to log, return immediately
cmd = '''cd /data/novel_v6_data && \
source /opt/v6_venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=0 && \
export NPROC_PER_NODE=1 && \
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
nohup llamafactory-cli train smoke_config.yaml > /data/novel_v6_data/smoke5.log 2>&1 & \
echo "PID=$!"
'''
print('Launching smoke test...')
i, o, e = c.exec_command(cmd, timeout=30)
out = o.read().decode(errors='replace')
print(out)
err = e.read().decode(errors='replace')
if err.strip():
    print('STDERR:', err)

# Wait and check progress
print('\nWaiting 60s for initialization...')
time.sleep(60)

# Check log
i, o, e = c.exec_command('tail -30 /data/novel_v6_data/smoke5.log', timeout=30)
print('=== smoke5.log (tail) ===')
print(o.read().decode(errors='replace'))

# Check if process still running
i, o, e = c.exec_command('ps aux | grep llamafactory | grep -v grep | wc -l', timeout=30)
print(f'Processes running: {o.read().decode(errors="replace").strip()}')

c.close()
print('\nDone')
