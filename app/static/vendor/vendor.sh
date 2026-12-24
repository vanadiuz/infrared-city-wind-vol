#!/bin/zsh
# Fetch three.js once into app/static/vendor (this folder). After this the app needs no network. usage: vendor.sh [version]
set -euo pipefail
V=${1:-0.188.0}; D=${0:A:h}; T=$(mktemp -d); trap 'rm -rf $T' EXIT
(cd $T && npm pack three@$V --silent >/dev/null && tar xzf three-$V.tgz)
mkdir -p $D; cp $T/package/build/three.{module,core}.js $T/package/examples/jsm/controls/OrbitControls.js $T/package/LICENSE $D/
# OrbitControls imports the bare name "three"; an import map would need an inline script, which the CSP forbids
sed -i '' "s#from 'three'#from './three.module.js'#" $D/OrbitControls.js
(cd $D && shasum -a 256 three.module.js three.core.js OrbitControls.js LICENSE > SHA256SUMS && cat SHA256SUMS)
