__all__ = ["RankGRPOTrainer"]


def __getattr__(name: str):
    if name != "RankGRPOTrainer":
        raise AttributeError(name)
    from .trainer import RankGRPOTrainer

    return RankGRPOTrainer
