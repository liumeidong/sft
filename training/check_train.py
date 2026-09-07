import paramiko, time, sys

SERVER = '10.10.8.177'
PASS = 'kl123.a'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)

def run(cmd, timeout=30):
    i, o, e = c.exec_command(cmd, timeout=timeout)
    return o.read().decode(errors='replace')

# Check if process still running
ps = run('ps aux | grep llamafactory | grep -v grep | wc -l').strip()
log_tail = run('tail -5 /data/novel_v6_data/full_train.log').strip()

if 'train_runtime' in log_tail or 'train metrics' in log_tail:
    print('TRAINING COMPLETE!')
    print(log_tail)
    sys.exit(0)
elif ps == '0':
    print('TRAINING PROCESS NOT RUNNING - check for errors')
    print(run('tail -30 /data/novel_v6_data/full_train.log'))
    sys.exit(1)
else:
    # Extract progress
    for line in log_tail.split('\n'):
        if 'it/s' in line or 's/it' in line:
            # Extract percentage
            if '%' in line:
                pct = line.split('%')[0].split('|')[-1].strip()
                print(f'Progress: {pct}% - {line[-80:].strip()}')
            break
    print(f'Process count: {ps}')
    print(f'GPU: {run("nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits").strip()}')

c.close()
