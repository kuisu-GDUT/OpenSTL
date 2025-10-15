cd /home/sukui/03.projects/01.pgt/OpenSTL
#conda activate OpenSTL

python tools/train.py \
    -d embryo_vedio_anno \
    --data_root /home/sukui/01.data/02.embryo_images \
    --lr 1e-3 \
    -c configs/mmnist/simvp/SimVP_gSTA.py \
    --gpus 1 2 3 \
    --ex_name embryo_vedio_simvp_gsta.v1
