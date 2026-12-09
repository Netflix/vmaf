#!/bin/sh
# Each error exit of the vmaf tool returns its own status. In an
# AddressSanitizer or LeakSanitizer build, memory still held at exit
# changes that status, so an error path that leaks fails this test.
set -u

vmaf=$1
failed=0

check() {
    want=$1
    name=$2
    shift 2
    status=0
    "$vmaf" --reference /dev/zero --distorted /dev/zero \
        --pixel_format 420 --bitdepth 8 --frame_cnt 1 "$@" \
        >/dev/null 2>&1 || status=$?
    if [ "$status" -ne "$want" ]; then
        echo "$name: exit status $status, expected $want"
        failed=1
    fi
}

check 255 "unknown feature" \
    --width 64 --height 64 --feature does_not_exist
check 255 "missing model file" \
    --width 64 --height 64 --model path=/nonexistent/model.json
# vmaf_read_pictures() refuses the pair with -EINVAL
check 234 "reference and distorted sizes differ" \
    --width_ref 64 --height_ref 64 --width_dist 32 --height_dist 32

exit $failed
