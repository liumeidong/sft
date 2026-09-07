import paramiko, os, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'
LOCAL_DIR = r'D:\test\sft\deploy_v6'
REMOTE_DIR = '/opt/deploy_v6'

def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
log('Connected to server')

sftp = c.open_sftp()

def ensure_remote_dir(sftp, rp):
    parts = rp.split('/')
    cur = ''
    for p in parts[1:]:
        cur = cur + '/' + p
        try:
            sftp.stat(cur)
        except Exception:
            try:
                sftp.mkdir(cur)
            except Exception:
                pass

count = 0
for root, dirs, files in os.walk(LOCAL_DIR):
    for f in files:
        lp = os.path.join(root, f)
        rel = os.path.relpath(lp, LOCAL_DIR).replace('\\', '/')
        rp = REMOTE_DIR + '/' + rel
        ensure_remote_dir(sftp, os.path.dirname(rp))
        sftp.put(lp, rp)
        count += 1
        log(f'  uploaded ({count}): {rel}')
log(f'Uploaded {count} files total')

def run(cmd, timeout=30):
    i, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors='replace')
    err = e.read().decode(errors='replace')
    print(f'$ {cmd}')
    print(out)
    if err.strip():
        print('STDERR:', err)

run('ls -la /opt/deploy_v6/scripts/')
run('head -5 /opt/deploy_v6/scripts/run.sh')

sftp.close()
c.close()
log('Upload complete')
