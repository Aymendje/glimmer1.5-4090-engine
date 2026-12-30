#!/bin/sh
# Run the server as an unprivileged user (GLIMMER_UID:GLIMMER_GID, 1000:1000 by default).
#
# Docker creates a missing bind-mounted folder as root, and earlier versions of this image wrote to it
# as root. So when started as root, first give the snapshot folders and the files the server wrote there
# to that user (GLIMMER_UID may have changed since), then give up root for good. Everything else in the
# folder is left alone, links included. Started as another user (`docker run --user`), change nothing.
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
    if [ -d "$dir" ] && [ ! -L "$dir" ] && ! as_user test -w "$dir"; then
        chown -h "$uid:$gid" "$dir" || echo "warning: $dir is not writable for user $uid" >&2
    fi
done
# The names that kv_cache.rs and scheduler.rs write, and no others.
set_of_files='/slots/radix-[0-9a-fA-F]{32}'
cache_file='radix_[0-9]{2,}\.kvpaged'
files="/slots/(radix\\.current|$cache_file|paused/job_[0-9]+_(swa|global)\\.bin)"
files="$files|$set_of_files/($cache_file|radix_[0-9]{2,}\\.part|new-manifest)"
if [ -d /slots ] && [ ! -L /slots ]; then
    find /slots -xdev -regextype posix-extended -mindepth 1 -maxdepth 2 ! -user "$uid" \
        \( -type d -regex "$set_of_files|/slots/paused" -o -type f -regex "$files" \) \
        -exec chown -h "$uid:$gid" {} + 2>/dev/null ||
        echo "warning: some saved cache files in /slots don't belong to user $uid" >&2
fi

export HOME=/tmp
exec setpriv --reuid="$uid" --regid="$gid" --clear-groups --no-new-privs "$server" "$@"
