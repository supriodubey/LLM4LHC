#!/usr/bin/env bash
# Install MadGraph5_aMC@NLO 3.5.12 (the version the dataset was made with) into DIR: download the tarball from
# Launchpad, check its md5 sum, unpack it and turn off automatic updates (generation/README.md, "Requirements").
# Then set the server file's mg5_dir ([generation] of config/servers/<server>.ini; MG5_DIR in config.sh) to
# DIR/MG5_aMC_v3_5_12.
#   env/install_madgraph.sh DIR
set -euo pipefail
DIR="$(realpath -m "${1:?usage: install_madgraph.sh DIR}")"
URL=https://launchpad.net/mg5amcnlo/3.0/3.5.x/+download/MG5_aMC_v3.5.12.tar.gz
MD5=70be2e69b0257301c7e66976d5778ff4
mkdir -p "$DIR"; cd "$DIR"
[[ -f MG5_aMC_v3.5.12.tar.gz ]] || curl -L -o MG5_aMC_v3.5.12.tar.gz "$URL"
echo "$MD5  MG5_aMC_v3.5.12.tar.gz" | md5sum -c -
tar xzf MG5_aMC_v3.5.12.tar.gz
cd MG5_aMC_v3_5_12
# no automatic updates, so MadGraph stays at 3.5.12, as in the installation that made the dataset
sed -i 's/^#* *auto_update *=.*/auto_update = 0/' input/mg5_configuration.txt
grep -q '^auto_update = 0' input/mg5_configuration.txt || echo 'auto_update = 0' >> input/mg5_configuration.txt
echo "installed: $DIR/MG5_aMC_v3_5_12  (set MG5_DIR to this in config.sh)"
echo "the sm model is imported once by the first job; nothing else is needed (no LHAPDF: the PDF is nn23lo1, built in)"
