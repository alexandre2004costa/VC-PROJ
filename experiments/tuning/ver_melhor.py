"""Print the best Optuna study result for the legacy detector search."""

import optuna

study = optuna.load_study(study_name="pool_ball_detection", storage="sqlite:///tuning.db")

print(f"Melhor F1-Score: {study.best_value:.4f}")
print("Parâmetros do Trial de Ouro:")
for key, value in study.best_params.items():
    print(f"    {key}: {value}")
