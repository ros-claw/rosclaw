#!/usr/bin/env bash
# Use the runner's Ubuntu archive and keyring for these Ubuntu-only dependencies.
# An outage at an unrelated vendor repository must not block the test jobs.
set -euo pipefail
sources=/etc/apt/sources.list.d/ubuntu.sources
if [[ ! -s "$sources" ]]; then
    sources=/etc/apt/sources.list
fi
test -s "$sources"
options=(-o "Dir::Etc::sourcelist=$sources" -o Dir::Etc::sourceparts=- -o Acquire::Retries=3)
sudo apt-get "${options[@]}" update --error-on=any
sudo apt-get "${options[@]}" install -y "$@"
