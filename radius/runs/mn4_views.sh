# The teacher outputs used by cnn_distilled.txt and mn4_distilled.txt; a copy is in ~/antibiogo_models. Run from radius/.
M=~/antibiogo_models
L=mobilenetv4_conv_aa_large.e230_r384_in12k_ft_in1k
S=mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k
sbatch teacher.sbatch /cluster/scratch/msayfiddinov/antibiogo_runs/views_mn4_l3m3.pt \
    $L=$M/Tl_256/best.pt $L=$M/Tl_s1/best.pt $L=$M/Tl_s2/best.pt $S=$M/Tm_256/best.pt $S=$M/Tm_s1/best.pt $S=$M/Tm_s2/best.pt
