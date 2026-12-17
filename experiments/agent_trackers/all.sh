cd "$(dirname "$0")"; export OMP_NUM_THREADS=2; PY="../lab/bin/python -W ignore ../arena/arena.py"
for m in t_base t_fastlk t_lk_oneplane; do echo "## $m"; nice -n 19 $PY $m.py; done
echo "## t_dis fast"; DIS=fast nice -n 19 $PY t_dis.py
echo "## t_dis fast one plane"; DIS=fast DIS_FIT=plane nice -n 19 $PY t_dis.py
uptime
