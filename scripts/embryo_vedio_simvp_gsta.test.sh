cd /home/sukui/03.projects/01.pgt/OpenSTL
#conda activate OpenSTL

# python tools/train.py \
#     -d embryo_vedio_anno \
#     --data_root /home/sukui/01.data/02.embryo_images \
#     --lr 1e-3 \
#     -c configs/mmnist/simvp/SimVP_gSTA.py \
#     --test \
#     --ckpt_path /home/sukui/03.projects/01.pgt/OpenSTL/work_dirs/embryo_vedio_simvp_gsta.v1/checkpoints/best.ckpt \
#     --gpus 0 \
#     --ex_name embryo_vedio_simvp_gsta.v2

# test
python tools/test.py \
    -d embryo_vedio_anno \
    --data_root /home/sukui/01.data/02.embryo_images \
    --lr 1e-3 \
    -c configs/mmnist/simvp/SimVP_gSTA.py \
    --test \
    --ckpt_path /home/sukui/03.projects/01.pgt/OpenSTL/work_dirs/embryo_vedio_simvp_gsta.inseq5-outseq5.v1/checkpoints/best.ckpt \
    --gpus 0 \
    --ex_name embryo_vedio_simvp_gsta.inseq5-outseq5.v1

