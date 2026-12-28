#!/bin/sh
# Stand-in for nvcc, used by test-no-gpu.sh: writes an empty object to the requested output file.
while [ $# -gt 0 ]; do
    if [ "$1" = "-o" ]; then
        out="$2"
    fi
    shift
done
echo | cc -x c -c - -o "$out"
