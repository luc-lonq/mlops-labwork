import hydra
from omegaconf import DictConfig, OmegaConf

from mlproject.training import fit_and_evaluate

import mlflow
from mlflow.models import infer_signature

from mlproject.tracking import data_hash, flatten, git_sha


@hydra.main(version_base=None, config_path="../../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    config = OmegaConf.to_container(cfg, resolve=True)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    with mlflow.start_run():
        mlflow.log_params(flatten(config))
        mlflow.set_tags({"git_sha": git_sha(), "data_hash": data_hash(cfg.data.raw_path)})

        result = fit_and_evaluate(config)
        mlflow.log_metrics(result.metrics)

        mlflow.sklearn.log_model(
            result.model,
            artifact_path="model",
            signature=infer_signature(result.X_train, result.model.predict(result.X_train)),
            input_example=result.X_train.head(3),
            registered_model_name=cfg.mlflow.registered_model_name if cfg.mlflow.register else None,
            # our own pipeline: the custom feature function and sklearn trees are safe to load
            skops_trusted_types=[
                "mlproject.features.add_features",
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

    print({k: round(v, 4) for k, v in result.metrics.items()})


if __name__ == "__main__":
    main()
