#!/bin/bash
python3 train_pg_f18.py HalfCheetah-v2 -ep 150 --discount 0.95 -n 100 -e 3 -l 2 -s 32 -b 50000 -lr 2e-2 --exp_name hc_b50000_r2e-2_no_rtg_no_baseline
python3 train_pg_f18.py HalfCheetah-v2 -ep 150 --discount 0.95 -n 100 -e 3 -l 2 -s 32 -b 50000 -lr 2e-2 -rtg --nn_baseline --exp_name hc_b50000_r2e-2
python3 train_pg_f18.py HalfCheetah-v2 -ep 150 --discount 0.95 -n 100 -e 3 -l 2 -s 32 -b 50000 -lr 2e-2 -rtg--exp_name hc_b50000_r2e-2_rtg
python3 train_pg_f18.py HalfCheetah-v2 -ep 150 --discount 0.95 -n 100 -e 3 -l 2 -s 32 -b 50000 -lr 2e-2 --nn_baseline --exp_name hc_b50000_r2e-2_baseline
