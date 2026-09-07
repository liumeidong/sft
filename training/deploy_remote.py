import paramiko, os, sys, time

SERVER = '10.10.8.177'
PASS = 'kl123.a'
LOCAL_DIR = r'D:\test\sft\deploy_v6'
REMOTE_DIR = '/opt/deploy_v6'

def log(msg):
    ts = time.strftime('%H:%M:%S')
    print(f"[{ts}] {msg}", flush=True)

def run(ssh, cmd, timeout=300):
    log(f"> {cmd[:100]}")
    i, o, e = ssh.exec_command(cmd, timeout=timeout)
    out = ""
    while not o.channel.exit_status_ready():
        if o.channel.recv_ready():
            out += o.read(4096).decode(errors='replace')
        if e.channel.recv_ready():
            out += e.read(4096).decode(errors='replace')
        time.sleep(1)
    out += o.read().decode(errors='replace')
    out += e.read().decode(errors='replace')
    # Print last 3000 chars to avoid context overflow
    if len(out) > 3000:
        print(out[-3000:], flush=True)
    else:
        print(out, flush=True)
    return out

def upload(sftp, local_root, remote_root):
    sftp.mkdir(remote_root, ignore_missing=True)
    for d in ['scripts', 'config', 'config/data']:
        try:
            sftp.mkdir(remote_root + '/' + d, ignore_missing=True)
        except:
            pass
    count = 0
    for root, dirs, files in os.walk(local_root):
        for f in files:
            lp = os.path.join(root, f)
            rel = os.path.relpath(lp, local_root).replace('\\', '/')
            rp = remote_root + '/' + rel
            try:
                sftp.stat(os.path.dirname(rp))
            except:
                sftp.mkdir(os.path.dirname(rp), ignore_missing=True)
            sftp.put(lp, rp)
            count += 1
    log(f"Uploaded {count} files")

def main():
    log("=" * 60)
    log("Connecting to training server...")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(SERVER, 22, 'root', PASS, timeout=30)
    log("Connected!")
    sftp = c.open_sftp()

    # Step 1: Check environment
    log("=" * 60)
    log("Step 1: Server Environment")
    log("=" * 60)
    run(c, "hostname && whoami && python3 --version")
    run(c, "nvidia-smi --query-gpu=name,memory.total --format=csv")
    run(c, "ls /data/")
    run(c, "ls /data/xs/*.txt")
    run(c, "ls /data/models/Qwen3.5-9B/ | head -5")
    run(c, 'pip list 2>/dev/null | grep -iE "torch|transformers|peft|bits|accelerate|datasets|llama"')

    # Step 2: Upload deploy_v6
    log("=" * 60)
    log("Step 2: Upload deploy_v6")
    log("=" * 60)
    upload(sftp, LOCAL_DIR, REMOTE_DIR)
    run(c, "ls -la /opt/deploy_v6/scripts/")
    run(c, "ls -la /opt/deploy_v6/config/")

    # Step 3: Setup LLaMA-Factory
    log("=" * 60)
    log("Step 3: Install LLaMA-Factory")
    log("=" * 60)
    run(c, "cd /opt/deploy_v6/scripts && bash setup.sh 2>&1", timeout=900)

    # Step 4: Run training
    log("=" * 60)
    log("Step 4: Training (generate data + LLaMA-Factory QLoRA + merge)")
    log("=" * 60)
    run(c, "cd /opt/deploy_v6/scripts && bash run.sh 2>&1", timeout=3600)

    # Step 5: Verify
    log("=" * 60)
    log("Step 5: Verification")
    log("=" * 60)
    run(c, "ls -la /data/output_v6_lf/ 2>/dev/null")
    run(c, "ls -la /data/output_v6_lf_merged/ 2>/dev/null")
    run(c, "tensorboard --logdir /data/output_v6_lf --host 0.0.0.0 &", timeout=5)

    sftp.close()
    c.close()
    log("=" * 60)
    log("DONE")
    log("=" * 60)

if __name__ == '__main__':
    main()
