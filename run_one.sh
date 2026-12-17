#!/usr/bin/env bash
# run_one.sh <name> <cmd...> — ОДИН запуск одного эксперимента: pidfile-flock,
# ожидание памяти (avail>=RUN_ONE_MIN_MEM, по умолч. 10G), тред-лимит, лог/RC в /tmp/<name>.log. Выход 0 если
# уже запущен (BUSY) — повторный лонч физически невозможен.
set -u
name="$1"; shift
lockf="/tmp/run_one_${name}.lock"
exec 9>"$lockf"
if ! flock -n 9; then echo "BUSY: $name уже запущен (pid $(cat /tmp/run_one_${name}.pid 2>/dev/null))"; exit 0; fi
for i in $(seq 1 240); do
  A=$(awk '/^MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$A" -ge "${RUN_ONE_MIN_MEM:-10}" ] && break
  echo "WAIT mem: avail=${A}G <10G (poll 60s)"; sleep 60
done
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
# trackio (AGENTS.md): локальная БД в репо, gitignored; скрипты экспериментов не задают сами
export TRACKIO_DIR="${TRACKIO_DIR:-/home/survivor/work/prism/.trackio}"
# Pre-launch гейт G9+G15 (17.12, Запрос 25; докстринг — tools/run_one_preflight.py):
# experiments/*.py, названные в cmd, обязаны (a) импортировать prism (ядро),
# (b) нести фактический trackio-вызов. Команды без experiments/*.py не блокируются.
# Нарушение = отказ лонча (fail-loud, exit 1).
_PREFLIGHT_REPO=/home/survivor/work/prism
_PYBIN="${_PREFLIGHT_REPO}/.venv/bin/python"
[ -x "$_PYBIN" ] || _PYBIN=$(command -v python3)
_PY_TOKENS=$(grep -oE "experiments/[A-Za-z0-9_./-]+\.py" <<< "$*" || true)
if [ -n "$_PY_TOKENS" ]; then
  PREFLIGHT_ARGS=()
  for _py in $_PY_TOKENS; do
    if [ -f "$_py" ]; then
      PREFLIGHT_ARGS+=("$_py")
    elif [ -f "${_PREFLIGHT_REPO}/$_py" ]; then
      PREFLIGHT_ARGS+=("${_PREFLIGHT_REPO}/$_py")
    else
      echo "PREFLIGHT: $_py не найден (ни относительно cwd, ни от корня репо) — проверка при лонче"
    fi
  done
  if [ "${#PREFLIGHT_ARGS[@]}" -gt 0 ]; then
    if ! "$_PYBIN" "${_PREFLIGHT_REPO}/tools/run_one_preflight.py" "${PREFLIGHT_ARGS[@]}"; then
      echo "RUN_GATE: отказ в лонче $name (нарушения G9/G15 выше)"
      exit 1
    fi
  fi
fi
: > "/tmp/${name}.log"
setsid nohup bash -c "cd /home/survivor/work/prism && nice -n 10 $* >> /tmp/${name}.log 2>&1; echo RUN_RC=\$? >> /tmp/${name}.log; rm -f /tmp/run_one_${name}.pid" </dev/null >/dev/null 2>&1 &
echo $! > /tmp/run_one_${name}.pid
echo "LAUNCHED $name wrapper=$(cat /tmp/run_one_${name}.pid) log=/tmp/${name}.log"
