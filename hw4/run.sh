#!/bin/bash
python3 main.py q3 --exp_name horizon10 --mpc_horizon 10
python3 main.py q3 --exp_name horizon15 --mpc_horizon 15
python3 main.py q3 --exp_name horizon20 --mpc_horizon 20
python3 main.py q3 --exp_name layers1 --nn_layers 1
python3 main.py q3 --exp_name layers2 --nn_layers 2
python3 main.py q3 --exp_name layers3 --nn_layers 3
python3 main.py q1
python3 main.py q2
python3 main.py q3
