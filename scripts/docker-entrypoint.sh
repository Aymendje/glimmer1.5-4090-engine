#!/bin/sh
# Run the server as an unprivileged user (GLIMMER_UID:GLIMMER_GID, 1000:1000 by default).
#
# Docker creates a missing bind-mounted folder as root, and earlier versions of this image wrote to it
# as root. So when started as root, first make the snapshot folders writable for that user, then give
# up root for good. Started as another user (`docker run --user`), change nothing.
set -eu

server=/usr/local/bin/glimmer-server
uid="${GLIMMER_UID:-1000}"
gid="${GLIMMER_GID:-1000}"

if [ "$(id -u)" != 0 ] || [ "$uid" = 0 ]; then
    exec "$server" "$@"
fi

as_user() {
    setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs "$@"
}

for dir in /slots /slots/paused; do
    if [ -d "$dir" ] && ! as_user test -w "$dir"; then
        chown "$uid:$gid" "$dir" || echo "warning: $dir is not writable for user $uid" >&2
    fi
done

export HOME=/tmp
exec setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs "$server" "$@"
