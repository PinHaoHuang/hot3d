#!/usr/bin/env bash

# Define the base directory and the MANO model path
BASE_PATH="/data/HOT3D_dataset"
MANO_MODEL_PATH="/data/mano_v1_2/models"

# Loop over all matching folders in BASE_PATH
for seq_folder in  "$BASE_PATH"/P0009_* "$BASE_PATH"/P0010_*; do

    # If none match or it's not actually a directory, skip
    if [ ! -d "$seq_folder" ]; then
        continue
    fi

    echo "Processing sequence: $seq_folder"

    python HOT3D_extract_images_contacts.py \
        --seq_path "$seq_folder" \
        --mano_model_path "$MANO_MODEL_PATH" \
        --save_rgb
done

