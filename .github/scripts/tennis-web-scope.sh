#!/usr/bin/env bash
# Chooses which Tennis Web apps (frontend, site) a CI event must check, from the
# event's Git diff, and writes frontend=<bool> and site=<bool> to $GITHUB_OUTPUT.
#
# Inputs (environment): EVENT (github.event_name), PUSH_BEFORE (push: previous
# commit), PR_HEAD (pull_request: head commit), REPOSITORY_URL (to fetch a push's
# previous commit when the shallow checkout lacks it), GITHUB_OUTPUT.
# Run from the repository root of the event's checkout (a PR's merge commit).
#
# Both apps are checked when this script or its workflow changes, and whenever
# the diff cannot be determined; the reason is printed. Paths are read
# NUL-separated and unquoted, so non-ASCII or unusual file names still match.
set -euo pipefail

WORKFLOW=.github/workflows/tennis-web.yml
SELF=.github/scripts/tennis-web-scope.sh

both() {
  echo "Checking both apps: $1"
  printf 'frontend=true\nsite=true\n' >> "$GITHUB_OUTPUT"
  exit 0
}

case "$EVENT" in
  pull_request)
    # The checkout is the merge commit; its first parent is the base it merges into.
    read -r _ base topic extra <<< "$(git rev-list --parents -n 1 HEAD)"
    [[ "$topic" == "$PR_HEAD" && -z "${extra:-}" ]] || both "the checkout is not this pull request's merge commit"
    ;;
  push)
    base="$PUSH_BEFORE"
    [[ "$base" =~ ^[0-9a-f]{40}$ && ! "$base" =~ ^0+$ ]] || both "the push has no previous commit"
    git cat-file -e "$base^{commit}" 2>/dev/null \
      || git fetch --quiet --no-tags --depth=1 "$REPOSITORY_URL" "$base" \
      || both "the previous commit $base could not be fetched"
    ;;
  *)
    both "a $EVENT event has no diff to compare"
    ;;
esac

changes="$(mktemp)"
trap 'rm -f "$changes"' EXIT
git diff --name-only -z --no-renames "$base" HEAD -- > "$changes" || both "git diff against $base failed"
frontend=false
site=false
while IFS= read -r -d '' path; do
  case "$path" in
    "$WORKFLOW" | "$SELF") both "$path changed" ;;
    src/tennis_web/frontend/* | src/tennis_web/backend/openapi.json) frontend=true ;;
    src/tennis_web/site/*) site=true ;;
  esac
done < "$changes"
echo "Changed since $base: frontend=$frontend site=$site"
printf 'frontend=%s\nsite=%s\n' "$frontend" "$site" >> "$GITHUB_OUTPUT"
