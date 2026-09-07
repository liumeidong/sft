"""V6 training deployment: upload, setup, launch training in background.

Uses user-authorized credentials for root@10.10.8.177.
Launches run.sh via nohup so training survives SSH disconnect;
writes PID + log path to /opt/deploy_v6/train.meta for later monitoring.
"""
import paramiko
import os
import time
import sys

SERVER = '10.10.8.177'
PASS = 'kl123.a'
USER = 'root'
LOCAL_DIR = r'D:\test\sft\deploy_v6'
REMOTE_DIR = '/opt/deploy_v6'
LOG_FILE = '/opt/deploy_v6/train.log'
PID_FILE = '/opt/deploy_v6/train.pid'
META_FILE = '/opt/deploy_v6/train.meta'


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(ssh, cmd, timeout=300):
    log(f"> {cmd[:120]}")
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    out = ""
    while not stdout.channel.exit_status_ready():
        if stdout.channel.recv_ready():
            out += stdout.channel.recv(4096).decode(errors='replace')
        if stderr.channel.recv_ready():
            out += stderr.channel.recv(4096).decode(errors='replace')
        time.sleep(1)
    out += stdout.read().decode(errors='replace')
    out += stderr.read().decode(errors='replace')
    print(out[-4000:] if len(out) > 4000 else out, flush=True)
    return stdout.channel.recv_exit_status(), out


def upload(sftp, local_root, remote_root):
    sftp.mkdir(remote_root, ignore_missing=True)
    for d in ['scripts', 'config', 'config/data']:
        try:
            sftp.mkdir(remote_root + '/' + d, ignore_missing=True)
        except Exception:
            pass
    count = 0
    for root, dirs, files in os.walk(local_root):
        for f in files:
            lp = os.path.join(root, f)
            rel = os.path.relpath(lp, local_root).replace('\\', '/')
            rp = remote_root + '/' + rel
            try:
                sftp.stat(os.path.dirname(rp))
            except Exception:
                sftp.mkdir(os.path.dirname(rp), ignore_missing=True)
            sftp.put(lp, rp)
            count += 1
            log(f"  uploaded ({count}): {rel}")
    log(f"Uploaded {count} files total")


def main():
    log("=" * 60)
    log("Step 1: Connecting to training server...")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(SERVER, 22, USER, PASS, timeout=30)
    log("Connected!")
    sftp = c.open_sftp()

    log("=" * 60)
    log("Step 2: Environment check")
    run(c, "hostname && whoami && python3 --version")
    run(c, "nvidia-smi --query-gpu=index,name,memory.total --format=csv")
    run(c, "ls /data/xs/*.txt | wc -l")
    run(c, "ls /data/models/Qwen3.5-9B/ | head -5")

    log("=" * 60)
    log("Step 3: Upload deploy_v6")
    upload(sftp, LOCAL_DIR, REMOTE_DIR)
    run(c, "ls -la /opt/deploy_v6/scripts/ && ls -la /opt/deploy_v6/config/")

    log("=" * 60)
    log("Step 4: Install LLaMA-Factory (setup.sh)")
    log("This takes ~10-15 min (torch + deps). Timeout 1500s.")
    rc, _ = run(c, "cd /opt/deploy_v6/scripts && bash setup.sh 2>&1", timeout=1500)
    log(f"setup.sh exit code: {rc}")
    if rc != 0:
        log("WARNING: setup.sh returned non-zero. Checking if llamafactory-cli exists anyway...")
    run(c, "which llamafactory-cli || ls /opt/v6_venv/bin/ | grep -i llama")

    log("=" * 60)
    log("Step 5: Launch training in BACKGROUND (nohup)")
    log("Training: 56794 samples x 1.5 epochs on 2 GPUs (0,2). Expect 1-3h.")
    # Kill any prior training
    run(c, "pkill -f 'llamafactory-cli train' 2>/dev/null; pkill -f 'run.sh' 2>/dev/null; sleep 2; true")
    # Write the launcher that sets CUDA_VISIBLE_DEVICES=0,2 (skip GPU1) and runs run.sh
    launcher = (
        "#!/bin/bash\n"
        "cd /opt/deploy_v6/scripts\n"
        "export CUDA_VISIBLE_DEVICES=0,2\n"
        f"nohup bash run.sh > {LOG_FILE} 2>&1 &\n"
        f"echo $! > {PID_FILE}\n"
        f"echo \"PID=$(cat {PID_FILE}) LOG={LOG_FILE}\" > {META_FILE}\n"
    )
    run(c, f"cat > /opt/deploy_v6/launch_train.sh <<'LAUNCHER'\n{launcher}LAUNCHER")
    run(c, "chmod +x /opt/deploy_v6/launch_train.sh")
    run(c, "bash /opt/deploy_v6/launch_train.sh")
    time.sleep(5)
    run(c, f"cat {META_FILE}")
    run(c, f"head -20 {LOG_FILE} 2>/dev/null || echo 'log not yet written'")

    log("=" * 60)
    log("TRAINING LAUNCHED IN BACKGROUND")
    log(f"Log: {LOG_FILE}")
    log(f"PID file: {PID_FILE}")
    log("Use monitor_train.py to tail the log and check progress.")

    sftp.close()
    c.close()
    log("SSH session closed. Training continues on server via nohup.")


if __name__ == '__main__':
    main()
