cd .
for s in 0 1 2; do for d in NF-UNSW-NB15-v3 NF-CSE-CIC-IDS2018-v3 NF-ToN-IoT-v3; do
 echo "[$(date +%H:%M:%S)] START $d $s"; python3 04_代码/37_end_to_end.py $d --seed $s 2>&1 | grep -v -i warn; done; done
echo ALLDONE
