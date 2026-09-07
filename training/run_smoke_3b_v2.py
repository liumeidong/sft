import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

# Launch smoke test in background - use bash -c with explicit redirect
launch_cmd = '''bash -c 'cd /data/novel_v6_data && source /opt/v6_venv/bin/activate && export CUDA_VISIBLE_DEVICES=0 && export NPROC_PER_NODE=1 && export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && nohup llamafactory-cli train smoke_config.yaml > /data/novel_v6_data/smoke6.log 2>&1 & echo LAUNCHED_PID=$!' '''

# Use get_transport to send command and read quickly
transport = c.get_transport()
chan = transport.open_session()
chan.exec_command(launch_cmd)
time.sleep(5)
# Read whatever is available
if chan.recv_ready():
    print('Output:', chan.recv(4096).decode(errors='replace'))
chan.close()

print('Smoke test launched, waiting 90s...')
time.sleep(90)

# Check log
i, o, e = c.exec_command('tail -40 /data/novel_v6_data/smoke6.log', timeout=30)
print('=== smoke6.log (tail) ===')
print(o.read().decode(errors='replace'))

i, o, e = c.exec_command('ps aux | grep llamafactory | grep -v grep | wc -l', timeout=15)
print(f'Processes: {o.read().decode(errors="replace").strip()}')

i, o, e = c.exec_command('nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits', timeout=15)
print(f'GPU memory:\n{o.read().decode(errors="replace")}')

c.close()
print('Done')
