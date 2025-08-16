mkdir data
wget "http://128.32.162.150/bdd100k/bdd100k_seg_maps.zip" -O "data/bdd100k_seg_maps.zip"
wget "http://128.32.162.150/bdd100k/bdd100k_images_10k.zip" -O "data/bdd100k_images_10k.zip"
# wget "http://128.32.162.150/bdd100k/bdd100k_labels.zip" -O "data/bdd100k_labels.zip"

unzip data/bdd100k_seg_maps.zip
unzip data/bdd100k_images_10k.zip
# unzip data/bdd100k_labels.zip

mkdir -p data/bdd100k/images
mv 10k data/bdd100k/images/10k

mkdir -p data/bdd100k/labels/sem_seg
mv color_labels data/bdd100k/labels/sem_seg/colormaps
mv labels data/bdd100k/labels/sem_seg/masks
# mv 100k data/bdd100k/labels/sem_seg/labels
