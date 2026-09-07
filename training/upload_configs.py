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

# Upload only config and scripts
files_to_upload = [
    (r'config\llama_factory_config.yaml', 'config/llama_factory_config.yaml'),
    (r'config\dataset_info.json', 'config/dataset_info.json'),
    (r'scripts\run.sh', 'scripts/run.sh'),
]

for local_rel, remote_rel in files_to_upload:
    lp = os.path.join(LOCAL_DIR, local_rel)
    rp = REMOTE_DIR + '/' + remote_rel
    ensure_remote_dir(sftp, os.path.dirname(rp))
    sftp.put(lp, rp)
    print(f'  uploaded: {remote_rel}')

# Also copy configs to /data/novel_v6_data for training
sftp.put(os.path.join(LOCAL_DIR, 'config', 'llama_factory_config.yaml'),
         '/data/novel_v6_data/llama_factory_config.yaml')
sftp.put(os.path.join(LOCAL_DIR, 'config', 'dataset_info.json'),
         '/data/novel_v6_data/dataset_info.json')
print('  copied configs to /data/novel_v6_data/')

sftp.close()

# Verify
def run(cmd, timeout=30):
    i, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors='replace')
    err = e.read().decode(errors='replace')
    return out, err

out, _ = run('head -3 /data/novel_v6_data/llama_factory_config.yaml')
print('Config check:', out.strip())

c.close()
print('Upload complete')
