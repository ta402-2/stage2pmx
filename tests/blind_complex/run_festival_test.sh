#!/bin/zsh
# Generates, verifies and renders the "festival" blind-test stage with one Blender version.
#   usage: run_festival_test.sh <path to Blender binary> <output folder>
# Uses -b --factory-startup; export BLENDER_USER_RESOURCES / BLENDER_USER_CONFIG / BLENDER_USER_DATAFILES to a scratch folder
# beforehand if you do not want Blender to touch your own preferences.
B="$1"; OUT="$2"; HERE="${0:A:h}"
"$B" -b --factory-startup -P "$HERE/make_festival.py" -- "$OUT" &&
"$B" -b --factory-startup -P "$HERE/verify_festival.py" -- "$OUT" "$HERE/make_festival.py" &&
"$B" -b --factory-startup -P "$HERE/render_festival.py" -- "$OUT" EEVEE Cam_Audience
