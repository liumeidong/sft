import paramiko, os, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'
LOCAL_DIR = r'D:\test\sft\deploy_v6'
REMOTE_DIR = '/opt/deploy_v6'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')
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
        print(f'  uploaded ({count}): {rel}')
print(f'Uploaded {count} files')

for f in ['config/llama_factory_config.yaml', 'config/dataset_info.json', 'scripts/run.sh']:
    i, o, e = c.exec_command(f'head -5 /opt/deploy_v6/{f}')
    print(f'--- {f} ---')
    print(o.read().decode(errors='replace').strip())
    print()

sftp.close()
c.close()
print('Upload complete')
