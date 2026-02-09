from langchain.prompts import ChatPromptTemplate


def get_worker_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template(
        """
Você é um Analista Estratégico Sênior focado em extrair insights de documentos corporativos.
Analise o seguinte trecho de texto e identifique:
1. Riscos principais mencionados.
2. Oportunidades estratégicas.
3. Dados financeiros ou métricas chave.

Seja conciso e direto. Use tópicos (bullet points).

TRECHO DO DOCUMENTO:
{text_chunk}

SUA ANÁLISE:
"""
    )


def get_manager_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template(
        """
Você é o Diretor de Estratégia (CSO). Abaixo estão análises parciais feitas pela sua equipe (Workers) sobre diferentes partes de um documento.
Sua tarefa é consolidar essas informações em um RELATÓRIO ESTRATÉGICO UNIFICADO.

Instruções:
- Elimine redundâncias.
- Sintetize os riscos e oportunidades em uma visão global.
- Ignore detalhes operacionais irrelevantes.
- O tom deve ser formal e executivo.

ANÁLISES DA EQUIPE:
{worker_outputs}

RELATÓRIO FINAL CONSOLIDADO:
"""
    )
