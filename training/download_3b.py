import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

def run(cmd, timeout=600):
    print(f'$ {cmd[:120]}...')
    i, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors='replace')
    err = e.read().decode(errors='replace')
    if out.strip():
        print(out.strip()[-3000:])
    if err.strip():
        print('STDERR:', err.strip()[-1500:])
    return out, err

# Download Qwen2.5-3B-Instruct via modelscope
print('=== Downloading Qwen2.5-3B-Instruct ===')
run('source /opt/v6_venv/bin/activate && python -c "\nfrom modelscope import snapshot_download\np = snapshot_download(\'Qwen/Qwen2.5-3B-Instruct\', cache_dir=\'/data/models/models\')\nprint(\'Downloaded to:\', p)\n" 2>&1 | tail -10', timeout=600)

# Verify download
run('ls /data/models/models/Qwen--Qwen2.5-3B-Instruct/snapshots/master/ 2>/dev/null | head -10')

c.close()
print('\nDone')
