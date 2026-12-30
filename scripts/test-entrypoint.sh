#!/bin/sh
# Checks which owners the entrypoint changes. Needs Docker and an image with setpriv and GNU find:
#   scripts/test-entrypoint.sh [IMAGE]
set -eu
image="${1:-ubuntu:24.04}"
here="$(cd "$(dirname "$0")" && pwd)"
docker run --rm -i --network none --entrypoint sh -v "$here/docker-entrypoint.sh:/entrypoint.sh:ro" "$image" <<'IN'
set -eu
printf '#!/bin/sh\nid -u > /tmp/ran-as\n' > /usr/local/bin/glimmer-server
chmod 755 /usr/local/bin/glimmer-server
set_name=radix-0123456789abcdef0123456789ABCDEF
mkdir -p /slots/paused/job_1_swa.bin.d /slots/$set_name/radix_05.kvpaged /slots/radix-notes "/slots/${set_name}0" /slots/other/$set_name /elsewhere
ours="paused $set_name radix.current radix_00.kvpaged radix_123.kvpaged paused/job_7_swa.bin paused/job_12_global.bin
    $set_name/radix_00.kvpaged $set_name/radix_01.part $set_name/new-manifest"
theirs="radix-notes radix-notes/keep.txt radix-notes/radix_00.kvpaged radix-notes.txt radix_ab.kvpaged radix_1.kvpaged radix_00.kvpaged.bak
    radix_00.part radixXcurrent new-manifest unrelated paused/job_ideas.txt paused/job_7_swa.txt paused/job__swa.bin paused/radix_00.kvpaged
    paused/job_1_swa.bin.d job_7_swa.bin $set_name/notes.txt $set_name/radix_05.kvpaged ${set_name}0 ${set_name}0/radix_00.kvpaged
    other other/$set_name other/$set_name/radix_00.kvpaged"
for f in $ours $theirs; do [ -e "/slots/$f" ] || touch "/slots/$f"; done
touch /elsewhere/radix_00.kvpaged
ln -s /elsewhere/radix_00.kvpaged /slots/radix_09.kvpaged
ln -s /elsewhere /slots/radix-00000000000000000000000000000000
chown -Rh 0:0 /slots /elsewhere
bad=0
expect() {
    got=$(stat -c %u:%g "$1")
    [ "$got" = "$2" ] || { echo "$1 belongs to $got, expected $2"; bad=1; }
}
# The second user takes over from the first.
for user in 1611 1711; do
    GLIMMER_UID=$user GLIMMER_GID=$((user + 1)) sh /entrypoint.sh
    [ "$(cat /tmp/ran-as)" = "$user" ] || { echo "ran as $(cat /tmp/ran-as)"; bad=1; }
    rm /tmp/ran-as
    expect /slots $user:$((user + 1))
    for f in $ours; do expect "/slots/$f" $user:$((user + 1)); done
    for f in $theirs radix_09.kvpaged radix-00000000000000000000000000000000; do expect "/slots/$f" 0:0; done
    expect /elsewhere 0:0
    expect /elsewhere/radix_00.kvpaged 0:0
done
# Folders that are links stay as they are, and so does what they lead to.
rm -r /slots/paused
ln -s /elsewhere /slots/paused
touch /elsewhere/job_3_swa.bin
GLIMMER_UID=1811 GLIMMER_GID=1812 sh /entrypoint.sh
for f in /slots/paused /elsewhere /elsewhere/job_3_swa.bin; do expect "$f" 0:0; done
[ $bad = 0 ] && echo "entrypoint: all owners as expected"
exit $bad
IN
