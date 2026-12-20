cd .; export NFV3_BIDIR_TTL=1
for s in 0 1 2; do echo "[$(date +%H:%M:%S)] START 09 $s"; python3 04_代码/09_constrained_attack.py NF-UNSW-NB15-v3 --seed $s > 03_结果/log09_s$s.txt 2>&1; echo "[$(date +%H:%M:%S)] END rc=$? 09 $s"; done; echo ALLDONE
