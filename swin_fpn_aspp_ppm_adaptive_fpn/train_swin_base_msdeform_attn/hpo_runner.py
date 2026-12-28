import optuna
import logging
import sys
import torch
from .train_finetune import run_trial

def objective(trial):
    """
    Optuna objective function.
    """
    # Suggest hyperparameters
    lr = trial.suggest_float("lr", 1e-6, 1e-4, log=True)
    weight_decay = trial.suggest_float("weight_decay", 0.01, 0.1, log=True)
    aux_loss_weight = trial.suggest_float("aux_loss_weight", 0.2, 0.6)
    boundary_loss_weight = trial.suggest_float("boundary_loss_weight", 0.8, 1.5)
    top_k_ratio = trial.suggest_float("top_k_ratio", 0.1, 0.4)
    focal_weight = trial.suggest_float("focal_weight", 0.5, 0.9)
    lovasz_weight = 1.0 - focal_weight

    # --- Log parameters ---
    logging.info(f"--- Starting Trial {trial.number} ---")
    logging.info(f"  Params: {trial.params}")

    # Build config for this trial
    config = {
        'log_file': f'hpo_logs/trial_{trial.number}.log',
        'save_path': None,  # Don't save models during HPO to save space
        'num_classes': 104,
        'batch_size_per_gpu': 8, # Using a slightly smaller batch size for stability with varied params
        'img_size': 640, # Using a smaller image size for faster HPO
        'epochs': 75, # Fewer epochs for HPO
        'early_stop_patience': 5,
        'learning_rate': lr,
        'eta_min': 1e-7,
        'weight_decay': weight_decay,
        'warmup_epochs': 3,
        'accumulate_steps': 1,
        'aux_loss_weight': aux_loss_weight,
        'boundary_loss_weight': boundary_loss_weight,
        'loss_weights': {'focal_weight': focal_weight, 'lovasz_weight': lovasz_weight},
        'num_workers': 8,
        'base_port': 13000, # Use a different port range for HPO
        'trial_id': trial.number, # For unique port per trial
        'backbone': {
            'backbone_name': 'swin_base_patch4_window7_224',
            'pretrained': True,
            'out_indices': (0, 1, 2, 3),
        },
        'sota': {
            'aspp_out_channels': 256,
            'ppm_out_channels': 512,
            'fusion_out_channels': 512,
        },
        'fpn_out_channels': 256,
        'top_k_ratio': top_k_ratio,
    }

    # Run the training trial
    best_miou = run_trial(config)
    
    logging.info(f"--- Finished Trial {trial.number} | mIoU: {best_miou:.4f} ---")

    return best_miou

def main():
    # Setup logging for the HPO study
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s',
                        handlers=[logging.FileHandler('hpo_main.log'), logging.StreamHandler(sys.stdout)])

    # Create a new study
    study_name = 'msdeform-attn-hpo'
    storage_name = f"sqlite:///{study_name}.db"
    
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_name,
        direction='maximize',
        load_if_exists=True
    )

    # Start the optimization
    n_trials = 100 # Number of trials to run
    logging.info(f"Starting HPO study '{study_name}' for {n_trials} trials.")
    study.optimize(objective, n_trials=n_trials)

    # Print study results
    logging.info("--- HPO Study Finished ---")
    logging.info(f"Number of finished trials: {len(study.trials)}")
    
    best_trial = study.best_trial
    logging.info("Best trial:")
    logging.info(f"  Value (mIoU): {best_trial.value:.4f}")
    logging.info("  Params: ")
    for key, value in best_trial.params.items():
        logging.info(f"    {key}: {value}")

if __name__ == '__main__':
    main()
