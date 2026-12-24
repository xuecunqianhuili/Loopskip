set -e
cd "$(dirname "$0")"
source env.sh "$1"
exec python -u "$R/precheck.py" --student 32 --out "$R/raw/${2:-pre32}.json"
