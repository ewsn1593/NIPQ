#!/bin/bash
batch='512'
lr='0.04'
decay='1e-5'
epoch='40'

model='resnet50'
dataset='imagenet'

a_scale='1'
w_scale='1'
bops_scale='3'

mode='fixedbit'
target='4'
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -u train.py \
        --model $model --mode $mode --target $target --bops_scale ${bops_scale} \
        --warmuplen 3 --ft_epoch 3 \
        --dataset $dataset --lr $lr --decay $decay  \
        --epoch $epoch --batch $batch --a_scale $a_scale --w_scale $w_scale\
        --ckpt ./checkpoint/${date}/${model}_${dataset}_${mode}_${epoch}_${a_scale}_${w_scale}_target_${target} \
        >& ./log/${model}_${dataset}_${mode}_${epoch}_${a_scale}_${w_scale}_target_${target}.log &