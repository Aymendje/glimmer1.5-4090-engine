#!/bin/sh
# Run the server as an unprivileged user (GLIMMER_UID:GLIMMER_GID, 1000:1000 by default).
#
# Docker creates a missing bind-mounted folder as root, and earlier versions of this image wrote to it
# as root. So when started as root, first give the snapshot folders and the files the server wrote there
# to that user (GLIMMER_UID may have changed since), then give up root for good. Other files in the folder
# are left alone. Started as another user (`docker run --user`), change nothing.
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
if [ -d /slots ]; then
    find /slots -xdev -mindepth 1 -maxdepth 2 \( -path '/slots/radix*' -o -path '/slots/paused' -o -path '/slots/paused/job_*' \) \
        ! -type l ! -user "$uid" -exec chown -h "$uid:$gid" {} + 2>/dev/null ||
        echo "warning: some saved cache files in /slots don't belong to user $uid" >&2
fi

export HOME=/tmp
exec setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs "$server" "$@"
