# -*- coding: utf-8 -*-
"""Upload API server to remote and launch it."""
import paramiko
import time

SERVER = "10.10.8.177"
PASS = "kl123.a"
LOCAL_API = r"D:\test\sft\deploy_v6\scripts\api_server.py"
REMOTE_API = "/data/novel_v6_data/api_server.py"

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, "root", PASS, timeout=30)
print("Connected")


def run(cmd, timeout=60):
    print(f"$ {cmd[:120]}")
    i, o, e = c.exec_command(cmd, timeout=timeout)
    out = o.read().decode(errors="replace")
    err = e.read().decode(errors="replace")
    if out.strip():
        print(out.strip()[-1500:])
    if err.strip():
        print("STDERR:", err.strip()[-1000:])
    return out, err


# Upload API server
sftp = c.open_sftp()
sftp.put(LOCAL_API, REMOTE_API)
print(f"Uploaded: {REMOTE_API}")
sftp.close()

# Check for leftover server process
run("ps aux | grep api_server | grep -v grep | awk '{print $2}' | xargs -r kill -9 2>/dev/null; echo cleaned")
time.sleep(2)

# Launch API server on GPU 0
launch_cmd = f"""bash -c 'source /opt/v6_venv/bin/activate && \
export CUDA_VISIBLE_DEVICES=0 && \
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True && \
nohup python {REMOTE_API} > /data/novel_v6_data/api_server.log 2>&1 & \
echo LAUNCHED_PID=$!'"""

transport = c.get_transport()
chan = transport.open_session()
chan.exec_command(launch_cmd)
time.sleep(5)
if chan.recv_ready():
    print(chan.recv(4096).decode(errors="replace"))
chan.close()

print("API server launching, waiting 60s for model load...")
time.sleep(60)

print("\n=== api_server.log ===")
run("tail -40 /data/novel_v6_data/api_server.log")

print("\n=== Process check ===")
run("ps aux | grep api_server | grep -v grep")

print("\n=== Port check ===")
run("ss -tlnp | grep 8000 || echo 'port 8000 not yet listening'")

# Quick health check
run("curl -s http://localhost:8000/health || echo 'health check failed'")

c.close()
print("\nDone - API server should be starting")
