# ====================================================================
# Training Configuration for DBCD Model (Optimized for Dual 48GB GPUs)
# ====================================================================

# -------------------
# Path and System
# -------------------
# DATA_PATH will be loaded from data.yaml
OUTPUT_DIR = "./runs"
# Increased workers for faster data loading on powerful systems
NUM_WORKERS = 16

# Log file and save path for the model
LOG_FILE = "dbcd_training.log"
SAVE_PATH = "dbcd_best.pth"

# -------------------
# Model & Dataset
# -------------------
NUM_CLASSES = 104
IMG_SIZE = 512

# -------------------
# Training Parameters
# -------------------
EPOCHS = 100

# Maximized batch size for 2x 48GB GPUs. Total batch size = 64 (32 per GPU).
# You can try increasing this further (e.g., 96, 128) if memory allows.
BATCH_SIZE = 24

# Linearly scaled learning rate for the larger batch size (original: 1e-4 for BS=4).
# New LR = 1e-4 * (64/4) = 1.6e-3
LR = 1.6e-3

BOUNDARY_WEIGHT = 20.0

# -------------------
# Cross-validation
# -------------------
K_FOLDS = 5
FOLD_IDX = 0
