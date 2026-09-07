import paramiko

SERVER = '10.10.8.177'
PASS = 'kl123.a'

c = paramiko.SSHClient()
c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
c.connect(SERVER, 22, 'root', PASS, timeout=30)
print('Connected')

def run(cmd, timeout=30):
    i, o, e = c.exec_command(cmd, timeout=timeout)
    return o.read().decode(errors='replace')

# Check full log for actual errors - look for Error, Traceback, RuntimeError, CUDA
print('=== Lines with Error/Traceback/RuntimeError/CUDA ===')
print(run("grep -n 'Error\\|Traceback\\|RuntimeError\\|CUDA\\|OOM\\|NCCL\\|assert\\|Exception' /data/novel_v6_data/full_train.log | head -40"))

print('\n=== First 80 lines of log ===')
print(run("head -80 /data/novel_v6_data/full_train.log"))

c.close()
