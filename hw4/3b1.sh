#!/bin/bash
python3 main.py q3 --exp_name action128 --num_random_action_selection 128
python3 main.py q3 --exp_name action4096 --num_random_action_selection 4096
python3 main.py q3 --exp_name action16384 --num_random_action_selection 16384
