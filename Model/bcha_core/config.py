import os
import torch


class Config:
    """Dataset, model, and training configuration without import-time filesystem side effects."""

    BASE_DIR = os.environ.get("BCHA_ROOT", os.path.abspath("."))
    DATASET_DIR = os.path.join(BASE_DIR, "datasets")
    OUTPUT_DIR = os.path.join(BASE_DIR, "phase19c_pilot_output")
    EXTRACT_DIR = os.path.join(BASE_DIR, "v3_extracted")

    FIT3D_ARCHIVE = os.path.join(DATASET_DIR, "fit3d_train.tar.gz")
    MMFIT_ARCHIVE = os.path.join(DATASET_DIR, "mm-fit.zip")
    NTU_ARCHIVE = os.path.join(DATASET_DIR, "ntu-rgbd-v2.zip")

    # Ontology Scope
    USE_EXTENDED_ONTOLOGY = True  # True: all 17 canonical exercise classes

    # Data Processing
    SEQ_LEN = 300
    STRIDE = 150
    BATCH_SIZE = 32

    # Model Architecture
    NUM_JOINTS = 17  # COCO-17 format
    IN_CHANNELS = 3  # x, y, z
    HIDDEN_DIM = 256
    DROPOUT = 0.3

    # Training
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LEARNING_RATE = 1e-3
    WEIGHT_DECAY = 1e-4
    EPOCHS = 60
