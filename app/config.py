from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    name: str = "llama3:8b"
    temperature: float = 0.0
    num_ctx: int | None = None


@dataclass(frozen=True)
class ChunkingConfig:
    chunk_size: int = 2000
    chunk_overlap: int = 200


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig = ModelConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    project_name: str = "Llama_MultiAgent_Strategy"
    metrics_file: str = "energy_metrics.csv"
