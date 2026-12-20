cd .
export NFV3_BIDIR_TTL=1
U=NF-UNSW-NB15-v3
t(){ echo "[$(date +%H:%M:%S)] START $*"; python3 "$@" > "03_结果/log_$(echo $* | tr ' /' '__' | cut -c1-80).txt" 2>&1; echo "[$(date +%H:%M:%S)] END rc=$? $*"; }
for s in 0 1 2 3 4 5 6 7 8 9; do t 04_代码/11_adaptive_search.py $U --seed $s --variant RAW; done
t 04_代码/35_strong_verify.py $U --variant RAW --models MLP,RF,XGB --settings LOOSE --seeds 0,1,2,3,4,5,6,7,8,9
for s in 0 1 2 3 4 5 6 7 8 9; do t 04_代码/29_realistic_search.py $U --seed $s --variant RAW; done
for s in 0 1 2; do t 04_代码/10_ablation.py actions $U --seed $s; done
for s in 0 1 2; do t 04_代码/30_iter_constrained_pgd.py $U --seed $s; done
for s in 0 1 2; do t 04_代码/26_pool_attack.py $U --split-seed $s --k 10 --variant RAW; done
t 04_代码/26_pool_attack.py $U --split-seed 0 --k 10 --variant RAW --init-only
t 04_代码/31_rq4_controls.py $U --split-seed 0 --variant RAW
for s in 0 1 2; do t 04_代码/32_defense_heldout.py $U --seed $s; done
for s in 0 1 2; do t 04_代码/09_constrained_attack.py $U --seed $s; done
echo ALLDONE
