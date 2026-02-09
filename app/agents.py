from collections.abc import Iterable

from app.prompts import get_manager_prompt, get_worker_prompt


def run_worker_agent(llm, chunk: str, chunk_id: int) -> str:
    """Executa a etapa de MAP (Worker)."""
    print(f"   [Worker {chunk_id}] Analisando trecho...")
    chain = get_worker_prompt() | llm
    response = chain.invoke({"text_chunk": chunk})
    return response.content


def run_manager_agent(llm, analyses_list: Iterable[str]) -> str:
    """Executa a etapa de REDUCE (Manager)."""
    print("   [Manager] Consolidando relatório final...")
    combined_input = "\n---\n".join(analyses_list)
    chain = get_manager_prompt() | llm
    response = chain.invoke({"worker_outputs": combined_input})
    return response.content
