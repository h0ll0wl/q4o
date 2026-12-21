# shims.sh (sourced) make_shims DIR: fake ssh, scp, curl, flock, sudo, systemctl... that write what they were asked to $SHIM_LOG and touch
# nothing. The tools reboot boards and stop services: a test may run them only after assert_shims.
# What a tool would do as root on a board to /etc and /usr/local/bin really runs, below $SHIM_ROOT.
SHIMMED="ssh scp curl flock sleep sudo systemctl jetson_clocks reboot"
make_shims() {
  mkdir -p "$1"
  for c in $SHIMMED; do printf '#!/bin/bash\nc=%s\n' $c > "$1/$c"; cat >> "$1/$c" <<'S'; chmod +x "$1/$c"; done
say() { { printf '%s' "$c"; printf ' %q' "$@"; echo; } >> "$SHIM_LOG"; }
case $c in
  sleep|jetson_clocks) exit 0;;
  sudo) exec "$@";;
  flock) say "$@"; while [[ $1 == -* ]]; do shift 2; done; shift; exec "$@";;
  ssh)
    say "$@"; while [[ $1 == -* ]]; do shift 2; done; h=${1#*@}; shift; cmd=$*
    case $cmd in
      *"pgrep -x"*) exit 1;;                                  # no other engine runs
      *"tar -C "*) mkdir -p "$SHIM_ROOT/engine/build"; tar -C "$SHIM_ROOT/engine" -xf -; echo binary > "$SHIM_ROOT/engine/build/q4o";;
      *"cat > "*) { printf '  stdin '; md5sum; } >> "$SHIM_LOG";;
      */etc/default/q4o*|*/etc/systemd/system*)
        mkdir -p "$SHIM_ROOT"/etc/{default,systemd/system} "$SHIM_ROOT/usr/local/bin"
        [ -n "${SHIM_SEED:-}" ] && [ -f "$SHIM_SEED/$h" ] && cp "$SHIM_SEED/$h" "$SHIM_ROOT/etc/default/q4o"
        cmd=$(sed -E "s#/etc/(default|systemd)#$SHIM_ROOT/etc/\1#g; s#/usr/local/bin/q4o#$SHIM_ROOT/usr/local/bin/q4o#g; s#cd [^ ]*/engine &&#cd $SHIM_ROOT/engine \&\&#" <<< "$cmd")
        bash -c "$cmd"; rc=$?
        for f in "$SHIM_ROOT"/etc/default/* "$SHIM_ROOT"/etc/systemd/system/*; do
          [ -f "$f" ] && { echo "  file ${f#"$SHIM_ROOT"} $(stat -c %a "$f")"; sed "s#$SHIM_ROOT##g; s/^/  | /" "$f"; } >> "$SHIM_LOG"
        done
        rm -rf "$SHIM_ROOT/etc"; exit $rc;;
      *"grep -c"*|*oc3_event*) echo 0;;
    esac;;
  curl) say "$@"; [[ " $* " != *" @- "* ]] || cat > /dev/null;;  # read it all, or the writer sometimes gets SIGPIPE
  *) say "$@";;
esac
exit 0
S
}
assert_shims() {  # DIR
  local c; for c in $SHIMMED; do [ "$(command -v $c)" = "$1/$c" ] || { echo "$c is not the shim: stopping" >&2; exit 1; }; done
}
