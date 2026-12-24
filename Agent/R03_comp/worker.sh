set -e
cd "$(dirname "$0")"
source env.sh "$1"
exec python -u "$R/evaluator.py" comp
