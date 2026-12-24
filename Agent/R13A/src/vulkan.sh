#!/bin/bash
set -euo pipefail
cd "$OUT"
mkdir -p env/vulkan
if [ ! -f env/vulkan/usr/lib/x86_64-linux-gnu/libvulkan.so.1 ]; then
  for url in https://mirrors.tuna.tsinghua.edu.cn/ubuntu https://archive.ubuntu.com/ubuntu; do
    curl -fsSL --max-time 45 "$url/pool/main/v/vulkan-loader/libvulkan1_1.3.204.1-2_amd64.deb" -o cache/vulkan.deb && break
  done
  echo '192adcff489996b3398e7e7c0012b98e9586b46fe9a9eb13fb02c0feba88548b  cache/vulkan.deb' | sha256sum -c
  dpkg-deb -x cache/vulkan.deb env/vulkan
fi
