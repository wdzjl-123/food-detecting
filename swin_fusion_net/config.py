# swin_fusion_net/config.py

# --- General Configuration ---
SEED = 42
DEVICE = 'cuda'
NUM_CLASSES = 104  # Example: FoodSeg103 has 104 classes (103 food + 1 background)
IMG_SIZE = 512

# --- Dataset Configuration ---
DATASET_PATH = '/home/ps/深度学习/ultralytics/datasets/FoodSeg103_final_split' # IMPORTANT: Please update this path
TRAIN_CSV = f'{DATASET_PATH}/train.csv'
VALID_CSV = f'{DATASET_PATH}/valid.csv'

# --- Training Configuration ---
EPOCHS = 100
BATCH_SIZE = 16  # Per GPU. Global batch size will be BATCH_SIZE * num_gpus
NUM_WORKERS = 8  # A good rule of thumb is 4 * num_gpus
LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-2
LR_SCHEDULER = 'CosineAnnealingLR' # Options: 'StepLR', 'CosineAnnealingLR'
OPTIMIZER = 'AdamW' # Options: 'Adam', 'AdamW'

# --- Model Configuration ---
MODEL_CONFIG = {
    'num_classes': NUM_CLASSES,
    'img_size': IMG_SIZE,
    
    'backbone': {
        'backbone_name': 'swin_base_patch4_window7_224_in22k', # A slightly smaller, efficient backbone
        'pretrained': True,
        'out_indices': (0, 1, 2, 3),
    },
    
    'fusion_net': {
        'ppm_out_channels': 512,
        'aspp_out_channels': 512,
        'context_fusion_channels': 512,
        'neck_out_channels': 256,
        'head_mid_channels': 256,
    },
}
