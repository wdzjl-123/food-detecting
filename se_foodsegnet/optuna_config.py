import optuna

def proxy_search_space(trial):
    """Search space for the fast proxy tuning stage (frozen backbone)."""
    return {
        "finetune_lr": trial.suggest_loguniform("finetune_lr", 1e-4, 5e-3), # Renamed from 'lr' to match config
        "weight_decay": trial.suggest_loguniform("weight_decay", 1e-4, 1e-2),
        "ce_weight": trial.suggest_uniform("ce_weight", 0.1, 0.4),
        "aux_loss_weight": trial.suggest_loguniform("aux_loss_weight", 1e-3, 5e-2),
        "boundary_loss_weight": trial.suggest_loguniform("boundary_loss_weight", 1e-3, 5e-2),
        "lovasz_weight": trial.suggest_uniform("lovasz_weight", 0.1, 0.5), # Added Lovasz weight to proxy search
        "dice_weight": trial.suggest_uniform("dice_weight", 0.1, 0.5), # Added Dice weight to proxy search
    }

def finetune_search_space(trial):
    """Search space for the fine-tuning stage (unfrozen backbone)."""
    return {
        "finetune_lr": trial.suggest_loguniform("finetune_lr", 5e-5, 1e-3), # Renamed from 'lr' to match config
        "weight_decay": trial.suggest_loguniform("weight_decay", 1e-4, 1e-2),
        "backbone_lr_multiplier": trial.suggest_uniform("backbone_lr_multiplier", 0.05, 0.2),
        "ce_weight": trial.suggest_uniform("ce_weight", 0.15, 0.35),
        "dice_weight": trial.suggest_uniform("dice_weight", 0.1, 0.5), # Added Dice weight to finetune search
        "lovasz_weight": trial.suggest_uniform("lovasz_weight", 0.1, 0.5), # Added Lovasz weight to finetune search
    }
