#!/usr/bin/env bash
# Symlink every mophongo skill directory in this folder (one that holds a SKILL.md) into
# ~/.claude/skills (or $CLAUDE_SKILLS_DIR). The checkout is the source of truth: the link points
# into it, so a `git pull` updates the installed skill with no reinstall. An existing real
# directory of the same name is never replaced: the script reports it and moves on, so move it
# aside yourself first. Copied from odyssey's skills/install.sh; only these comments differ.
#
#   skills/install.sh            # link
#   skills/install.sh --dry-run  # show what would be done
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${CLAUDE_SKILLS_DIR:-$HOME/.claude/skills}"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

found=0
for skill in "$HERE"/*/; do
  [ -f "$skill/SKILL.md" ] || continue
  found=1
  name="$(basename "$skill")"
  link="$TARGET/$name"
  if [ -L "$link" ]; then
    [ "$(readlink "$link")" = "${skill%/}" ] && { echo "ok       $name"; continue; }
    echo "relink   $name (was -> $(readlink "$link"))"
    [ "$DRY" = 1 ] || ln -sfn "${skill%/}" "$link"
  elif [ -e "$link" ]; then
    echo "SKIPPED  $name: $link exists and is not a symlink; move it aside to use the repository version"
  else
    echo "link     $name"
    [ "$DRY" = 1 ] || { mkdir -p "$TARGET"; ln -s "${skill%/}" "$link"; }
  fi
done
[ "$found" = 1 ] || echo "no skills (directories with SKILL.md) in $HERE yet"
