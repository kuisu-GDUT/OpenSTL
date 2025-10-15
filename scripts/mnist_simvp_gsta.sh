cd /home/sukui/03.projects/01.pgt/OpenSTL
export PYTHONPATH=$PYTHONPATH:`pwd`:`pwd`

#conda activate OpenSTL

python tools/train.py -d mmnist --lr 1e-3 -c configs/mmnist/simvp/SimVP_gSTA.py --ex_name mmnist_simvp_gsta1 --gpus 1 2 \
