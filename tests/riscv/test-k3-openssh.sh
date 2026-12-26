#!/usr/bin/env bash
# Used only inside test-k3-kit.sh's temporary working directory. Exercise
# OpenSSH over pipes with one-use keys. No TCP listener, agent or user config.
set -euo pipefail
umask 077
[[ -x bin/session && -d board && $(id -u) != 0 ]]
server=$(command -v sshd)
client=$(command -v ssh)
ssh-keygen -q -t ed25519 -N '' -f identity
ssh-keygen -q -t ed25519 -N '' -f host
printf 'k3-fixture %s\n' "$(<host.pub)" > known_hosts
cat > server.conf <<EOF
HostKey $PWD/host
AllowUsers $(id -un)
AuthorizedKeysFile $PWD/identity.pub
PermitRootLogin no
PasswordAuthentication no
KbdInteractiveAuthentication no
AuthenticationMethods publickey
DisableForwarding yes
PermitTTY no
PermitUserRC no
ForceCommand $PWD/bin/session
EOF
cat > client.conf <<EOF
Host k3-fixture
    Hostname k3-fixture
    User $(id -un)
    IdentityFile $PWD/identity
    IdentityAgent none
    IdentitiesOnly yes
    GlobalKnownHostsFile /dev/null
    UserKnownHostsFile $PWD/known_hosts
    StrictHostKeyChecking yes
    ProxyCommand $server -i -e -f $PWD/server.conf
EOF
cat > bin/ssh <<EOF
#!/usr/bin/env bash
exec "$client" -F "$PWD/client.conf" "\$@"
EOF
echo "Using isolated OpenSSH client and stdin/stdout server."
