#!/bin/bash
# Auto-deploy V3 adapter when training finishes — runs via cron
LOG=/data/auto_deploy.log
SENTINEL=/data/.deploy_v3_done
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') - $1" | tee -a $LOG; }

# Skip if already deployed
if [ -f "$SENTINEL" ]; then
    exit 0
fi

TRAIN_PID=$(/usr/bin/pgrep -f 'train_v3.py' || true)
if [ -n "$TRAIN_PID" ]; then
    exit 0  # Still training, silent exit
fi

log "========================================="
log "Training finished! Starting V3 deploy..."

# Find latest checkpoint
CKPT=$(ls -d /data/output_v3/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1)
if [ -z "$CKPT" ]; then
    log "ERROR: No checkpoint found in /data/output_v3/"
    exit 1
fi
log "Checkpoint: $CKPT"

# Verify adapter exists
if [ ! -f "$CKPT/adapter_model.safetensors" ]; then
    log "ERROR: No adapter_model.safetensors in $CKPT"
    exit 1
fi

ADAPTER_SIZE=$(stat -c%s "$CKPT/adapter_model.safetensors")
log "Adapter size: $(( ADAPTER_SIZE / 1024 / 1024 ))MB"

# Step 1: Copy V3 adapter to deploy server
log "Copying V3 adapter to 192.168.2.149..."
SSHPASS='kl123.a' sshpass -e ssh -o StrictHostKeyChecking=no root@192.168.2.149 "mkdir -p /data/model/v3"
SSHPASS='kl123.a' sshpass -e scp -o StrictHostKeyChecking=no \
    "$CKPT/adapter_model.safetensors" \
    "$CKPT/adapter_config.json" \
    root@192.168.2.149:/data/model/v3/
log "V3 adapter copied to /data/model/v3/"

# Step 2: Update webdemo to use V3 adapter (only if not already done)
log "Updating webdemo to V3..."
SSHPASS='kl123.a' sshpass -e ssh -o StrictHostKeyChecking=no root@192.168.2.149 "bash -c '
    cd /data/model
    if [ ! -f webdemo_v2.py.bak ]; then
        cp webdemo_v2.py webdemo_v2.py.bak
    fi
    # Only update if still pointing to old path
    if grep -q \"^A = \\\"/data/model\\\"\" webdemo_v2.py 2>/dev/null; then
        sed -i \"s|^A = \\\"/data/model\\\"|A = \\\"/data/model/v3\\\"|\" webdemo_v2.py
        echo \"Updated adapter path to /data/model/v3\"
        sed -i \"s|V2|V3|\" webdemo_v2.py
    else
        echo \"Adapter path already updated, skipping sed\"
    fi
'"
log "Webdemo updated"

# Step 3: Restart tmux session
log "Restarting API service..."
SSHPASS='kl123.a' sshpass -e ssh -o StrictHostKeyChecking=no root@192.168.2.149 "bash -c '
    tmux kill-session -t novel 2>/dev/null || true
    sleep 3
    cd /data/model
    tmux new-session -d -s novel python3.11 /data/model/webdemo_v2.py
    sleep 8
    tmux has-session -t novel 2>/dev/null && echo \"tmux session novel started\" || echo \"FAILED to start tmux\"
'"
log "Service restarted"

# Step 4: Verify deployment
log "Verifying deployment..."
sleep 5
RESP=$(SSHPASS='kl123.a' sshpass -e ssh -o StrictHostKeyChecking=no root@192.168.2.149 \
    "curl -s http://localhost:8080/health 2>/dev/null || echo 'API_NOT_READY'")
log "Health check: $RESP"

if echo "$RESP" | grep -q '"ok".*true'; then
    log "=== V3 DEPLOYMENT SUCCESSFUL ==="
    touch "$SENTINEL"
    log "Sentinel created: $SENTINEL — auto-deploy complete"
else
    log "WARNING: Health check returned unexpected response. Check API manually."
fi
