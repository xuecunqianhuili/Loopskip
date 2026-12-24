#!/bin/bash
cd "$(dirname "$0")"
while [[ ! -e raw/close && ! -e raw/finish ]]; do
    python report.py
    sleep 90
done
python report.py
