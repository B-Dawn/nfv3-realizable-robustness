cd .; export NFV3_BIDIR_TTL=1
for r in 0.5 1; do for s in 0 1 2; do echo "[$(date +%H:%M:%S)] ack $r $s"; python3 04_代码/18_ack_sensitivity.py NF-UNSW-NB15-v3 --seed $s --ratio $r > /dev/null 2>&1; done; done; echo ALLDONE
