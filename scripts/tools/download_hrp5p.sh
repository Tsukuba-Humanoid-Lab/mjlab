#!/usr/bin/env bash
# Download the AIST HRP-5P MJCF, meshes and PD gains into the mjlab asset zoo.
#
# The model lives in the private isri-aist/hrp5p_mj_description repository, so it
# is not bundled with mjlab. You need read access to that repository (SSH key or
# HTTPS credentials configured for git).
#
# Usage:
#   scripts/tools/download_hrp5p.sh            # Pinned commit.
#   scripts/tools/download_hrp5p.sh <git-ref>  # Any branch, tag or commit.
#
# Set HRP5P_REPO_URL to clone from a different remote (e.g. an SSH URL).

set -euo pipefail

REPO_URL="${HRP5P_REPO_URL:-https://github.com/isri-aist/hrp5p_mj_description.git}"
REF="${1:-51071459991d605379c5222d369b944e70e36411}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEST="${ROOT}/src/mjlab/asset_zoo/robots/hrp5p"

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

echo "Fetching ${REPO_URL} @ ${REF}"
git -C "${TMP}" init -q
git -C "${TMP}" remote add origin "${REPO_URL}"
git -C "${TMP}" fetch -q --depth 1 origin "${REF}"
git -C "${TMP}" checkout -q FETCH_HEAD

rm -rf "${DEST}/xmls" "${DEST}/meshes" "${DEST}/pdgains"
mkdir -p "${DEST}/xmls"
cp "${TMP}/xml/HRP5Pmain.xml" "${DEST}/xmls/"
cp -r "${TMP}/meshes" "${DEST}/meshes"
cp -r "${TMP}/pdgains" "${DEST}/pdgains"

echo "HRP-5P assets installed in ${DEST}"
