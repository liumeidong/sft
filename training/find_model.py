import paramiko, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'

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

# Find the exact model path
run('find /data/models -name "config.json" -path "*Qwen2.5-3B*" 2>/dev/null')

c.close()
