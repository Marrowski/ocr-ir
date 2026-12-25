trap 'kill $! 2>/dev/null; exit 0' TERM INT

install -m 600 /keys/key /tmp/key || exit 1

while true; do
  ssh -N -i /tmp/key -L "0.0.0.0:8080:$TUNNEL_TARGET" \
    -o BatchMode=yes -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes \
    -o StrictHostKeyChecking=yes -o UserKnownHostsFile=/keys/known_hosts \
    -o ConnectTimeout=10 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
    "$TUNNEL_SSH" 2>/tmp/error &
  wait $!
  cat /tmp/error >&2
  if grep -q "Permission denied" /tmp/error; then pause=300; else pause=5; fi
  echo "The tunnel is closed. Next attempt in $pause s." >&2
  sleep $pause &
  wait $!
done
