import optuna
import sys

def analyze_study():
    """Loads an Optuna study from the database and prints a summary."""
    study_name = "swin_sota_search"  # Should match the name used in train.py
    storage_name = "sqlite:///optuna_study.db"

    try:
        study = optuna.load_study(study_name=study_name, storage=storage_name)
    except KeyError:
        print(f"Error: Study ''{study_name}'' not found in '{storage_name}'.")
        print("Please make sure you have run the training script first to create the study.")
        sys.exit(1)

    print(f"Analysis for study: {study.study_name}")
    print(f"Number of finished trials: {len(study.trials)}")

    # --- Sort trials by their value (mIoU) in descending order ---
    completed_trials = sorted(
        [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE],
        key=lambda t: t.value, 
        reverse=True
    )

    print("\n--- All Completed Trials (sorted by best mIoU) ---")
    for i, trial in enumerate(completed_trials):
        print(f"  Trial {trial.number}:")
        print(f"    mIoU: {trial.value:.4f}")
        print(f"    Params:")
        for key, value in trial.params.items():
            # Format float values to be more readable
            if isinstance(value, float):
                print(f"      {key}: {value:.6f}")
            else:
                print(f"      {key}: {value}")
        print("-" * 20)

    if not completed_trials:
        print("No completed trials yet.")
        return

    # --- Best Trial Summary ---
    best = study.best_trial
    print("\n--- Best Trial Summary ---")
    print(f"  Trial Number: {best.number}")
    print(f"  Best mIoU: {best.value:.4f}")
    print("  Best Hyperparameters:")
    for key, value in best.params.items():
        if isinstance(value, float):
            print(f"    {key}: {value:.6f}")
        else:
            print(f"    {key}: {value}")
    print("--------------------------")

if __name__ == "__main__":
    analyze_study()
