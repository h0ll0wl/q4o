# site.sh (sourced, by sh or bash) reads the site file, q4o.env: hosts, user, directories, ports. It is $Q4O_ENV, or in the repository's root, or,
# on a board, in the engine's folder, where tools/engine-run.sh puts a copy.
site_file=${Q4O_ENV:-}
[ -n "$site_file" ] || for site_file in "$(dirname "$0")/../q4o.env" "$(dirname "$0")/../../q4o.env"; do [ ! -f "$site_file" ] || break; done
[ -f "$site_file" ] || { echo "${0##*/}: no site file: copy q4o.env.example to q4o.env in the repository's root and fill it in" >&2; exit 2; }
site_file=$(cd "$(dirname "$site_file")" && pwd)/${site_file##*/}
. "$site_file"
for site_v in HEAD_HOST SSH_USER DATA_MOUNT Q4O_DATA MODEL_DIR SERVE_PORT LINK_PORT CONTEXT LOCK_DIR; do
  eval "[ -n \"\${$site_v:-}\" ]" || { echo "${0##*/}: $site_v is not set in $site_file" >&2; exit 2; }
done
WORKER_HOST=${WORKER_HOST:-} HEAD_NAME=${HEAD_NAME:-head} WORKER_NAME=${WORKER_NAME:-worker} LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-$DATA_MOUNT/llama.cpp}
export Q4O_DATA
# render FILE: a unit's template with this site's values
render() {
  sed -e "s|@HEAD@|$HEAD_NAME|g" -e "s|@WORKER@|$WORKER_NAME|g" -e "s|@WORKER_CAPS@|$(echo "$WORKER_NAME" | tr a-z A-Z)|g" -e "s|@USER@|$SSH_USER|g" \
    -e "s|@MOUNT@|$DATA_MOUNT|g" -e "s|@DATA@|$Q4O_DATA|g" -e "s|@SERVE_PORT@|$SERVE_PORT|g" -e "s|@LINK_PORT@|$LINK_PORT|g" -e "s|@CONTEXT@|$CONTEXT|g" "$1"
}
