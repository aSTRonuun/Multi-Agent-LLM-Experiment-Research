import time
from collections.abc import Iterable

from codecarbon import EmissionsTracker
from langchain.text_splitter import RecursiveCharacterTextSplitter

from app.agents import run_manager_agent, run_worker_agent
from app.config import ExperimentConfig


def split_document(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_text(text)


def run_experiment(document_text: str, llm, config: ExperimentConfig) -> tuple[str, float, float]:
    print(f"--- INICIANDO EXPERIMENTO COM {config.model.name} ---")

    tracker = EmissionsTracker(
        project_name=config.project_name,
        output_file=config.metrics_file,
    )
    tracker.start()

    start_time = time.time()
    emissions = 0.0
    final_report = ""

    try:
        chunks = split_document(
            document_text,
            chunk_size=config.chunking.chunk_size,
            chunk_overlap=config.chunking.chunk_overlap,
        )
        print(f"Documento dividido em {len(chunks)} partes.")

        worker_results: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            analysis = run_worker_agent(llm, chunk, i)
            worker_results.append(analysis)

        final_report = run_manager_agent(llm, worker_results)

        print("\n--- RELATÓRIO FINAL GERADO ---")
        print(final_report[:500] + "...")
    finally:
        emissions = tracker.stop()
        end_time = time.time()

    duration = end_time - start_time
    print(f"\n--- FIM DO EXPERIMENTO ---")
    print(f"Tempo Total: {duration:.2f}s")
    print(f"Emissões estimadas: {emissions} kgCO2eq")
    print(f"Métricas salvas em '{config.metrics_file}'")

    return final_report, emissions, duration
