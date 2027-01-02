#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# P0 #38: fail closed before allocating GPU, downloading or generating fixtures
# that could be misidentified as real A/V. Use gen_5s_av_test.py --dry-run for
# isolated CPU contract testing. Separate M1 video smoke is unchanged.
set -euo pipefail
printf '%s\n' 'NOT_RUN: real Film/Avatar A/V checkpoint, renderer and provenance not wired.' >&2
exit 2
