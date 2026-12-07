#!/bin/bash
# ---------------------------------------------------------------------------
# # build_gate.sh
#
# **What it is:** proves the simulator still builds before an attempt is
# spent on it, and repairs the one kind of corruption that cannot repair
# itself.
#
# ## Why this file exists
#
# This file exists because of a five-hour failure that produced nothing.
# Three training cells each triggered a build, which meant three builds
# running at once against one shared build directory. During a reconfigure
# they corrupted the dependency cache, and after that every build died in
# about two seconds.
#
# Worse, the failure was silent: the launcher returned without starting the
# simulator, so the environment simply waited out its four-minute timeout,
# 198 times over.
#
# So now the build is proved once, up front, before any cell runs -- and if
# the cache is corrupt, it is deleted and rebuilt rather than used.
#
# ## What it reads, and what it writes
#
# - **Reads** the simulator build state.
# - **Writes** nothing but its own output, and its exit status is the answer.
# - **Comes before** any training in this folder.
#
# It exists because a build check once sat *inside* the per-episode loop, so
# every episode re-ran cmake and ninja; parallel cells then corrupted the build
# cache and five hours of attempts produced zero decisions. Build once, up
# front, and check the exit status -- not whether an output file appeared,
# which is true even when the build failed.
#
# ## How to run it
#
# ```bash
# ./build_gate.sh
# ```
#
# *Below this banner is the file's original engineering note. It is kept
#  because it records the measurements and the bugs behind each decision.*
# ---------------------------------------------------------------------------

# build_gate.sh -- prove the ns-3 scenario is buildable BEFORE spending an
# attempt on it, and repair the one corruption that cannot repair itself.
#
# WHAT WENT WRONG WITHOUT THIS GATE (3 Dec 2026, 06:06 -> 11:11)
# Three parallel cells each ran `./ns3 run`, which runs `cmake --build`, which
# runs `ninja` -- three concurrent ninja processes against the ONE shared
# cmake-cache. During a cmake reconfigure they corrupted `.ninja_deps`. After
# that EVERY ninja invocation, including a dry run, died with SIGSEGV in ~2 s.
# `./ns3 run` then returned without launching the scenario, so the env waited
# its whole 240 s reset timeout for a message that could never come. Five
# resets per attempt x six attempts x three watchdog relaunches = 5 h 5 min of
# wall clock and ZERO decisions, with the watchdog correctly detecting the
# stall each time and correctly relaunching into the same wall.
#
# The watchdog was not the problem. Relaunching cannot fix a build.
#
# THE TWO THINGS THIS GATE DOES
#  1. Serializes the build under flock, so concurrent ninja on one build
#     directory -- the thing that caused the corruption -- cannot happen again.
#  2. Checks the EXIT STATUS, not whether the binary exists. A stale binary
#     from a previous build sits there happily while the build fails; gating on
#     the file would have waved this exact failure through.
#     Then, on failure, it treats `.ninja_deps` as what it is -- a CACHE -- and
#     removes it before retrying once. That is the documented repair for a
#     segfaulting ninja, and it is what took 5 hours to find by hand.
#
# Pairs with pypatch/sitecustomize.py, which stops episodes invoking ninja at
# all. Either alone would have prevented the livelock; both make it unlikely to
# return by a route I have not thought of.
#
# Exit 0 == the scenario is built and the binary is executable. Any other exit
# means do not start training.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NS3_ROOT="${NS3_ROOT:-/home/shuvo/NS3-project/ns-allinone-3.44/ns-3.44}"
TARGET="${NS3_SCENARIO:-scenario4_rl_twt_ofdma}"
BIN="$NS3_ROOT/build/scratch/scenario4-rl-agent/ns3.44-${TARGET}-optimized"
LOCK="$HERE/.build_gate.lock"
GLOG="$HERE/logs/build_gate.log"
WAIT_S="${BUILD_LOCK_WAIT_S:-2400}"

mkdir -p "$HERE/logs"
glog(){ echo "$(date '+%F %T') [gate] $*" >> "$GLOG"; }

# Serialize. fd 9 is released when this short-lived script exits; nothing long
# running is spawned under it, so no child can inherit and hold the lock (an
# orphaned `sleep` holding an inherited flock has cost this project days).
exec 9>"$LOCK" || { glog "cannot open $LOCK"; exit 1; }
if ! flock -w "$WAIT_S" 9; then
  glog "could not take the build lock in ${WAIT_S}s"
  exit 1
fi

cd "$NS3_ROOT" || { glog "no ns-3 root at $NS3_ROOT"; exit 1; }

attempt(){
  ./ns3 build "$TARGET" >> "$GLOG" 2>&1
  return $?
}

attempt
rc=$?
if [ "$rc" -ne 0 ]; then
  glog "build FAILED (exit $rc) -- removing .ninja_deps and retrying once"
  # 139 == SIGSEGV, the corrupt-deps signature, but the repair is harmless for
  # any failure: ninja regenerates the file from the compilers' depfiles.
  if [ -f cmake-cache/.ninja_deps ]; then
    mv -f cmake-cache/.ninja_deps \
          "cmake-cache/.ninja_deps.corrupt.$(date '+%Y%m%d%H%M%S')" 2>/dev/null
  fi
  attempt
  rc=$?
  if [ "$rc" -ne 0 ]; then
    glog "build FAILED AGAIN (exit $rc) -- not a deps-cache problem; refusing"
    exit 1
  fi
  glog "repaired: build succeeded after clearing .ninja_deps"
fi

# Belt to the exit status' braces, never a substitute for it.
if [ ! -x "$BIN" ]; then
  glog "build reported success but $BIN is missing or not executable"
  exit 1
fi

glog "OK ($TARGET built, binary $(stat -c '%s' "$BIN") bytes)"
exit 0
