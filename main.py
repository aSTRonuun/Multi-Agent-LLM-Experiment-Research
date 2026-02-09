from app.config import ExperimentConfig
from app.experiment import run_experiment
from app.model import build_llm


def create_sample_text(repetitions: int = 5) -> str:
    return (
        """
Relatório de Desempenho e Estratégia Petrobras (Ciclo 2025)
1. Panorama Financeiro e Investimentos (CAPEX)
A Petrobras encerrou o período com um EBITDA robusto, impulsionado pela resiliência operacional no Pré-sal. O Plano Estratégico 2025-2029 prevê investimentos totais de US$ 102 bilhões. Destes, cerca de US$ 73 bilhões são destinados ao segmento de Exploração e Produção (E&P), com foco na manutenção da curva de produção e na expansão das unidades de FPSO nos campos de Búzios e Tupi. A companhia mantém sua política de dividendos atrelada ao fluxo de caixa livre, visando garantir a sustentabilidade financeira enquanto aumenta a parcela de investimentos em ativos de baixo carbono. O endividamento bruto permanece controlado abaixo do teto de US$ 65 bilhões, assegurando grau de investimento pelas principais agências de risco.

2. Excelência Operacional e Refino
A produção média de óleo e gás natural atingiu a marca de 2,8 milhões de barris de óleo equivalente por dia (boed). Um marco importante foi a entrada em operação de novas plataformas no Campo de Mero, utilizando tecnologias de separação de CO2 diretamente no leito marinho (HISEP). No segmento de Refino, Transporte e Comercialização (RTC), a Petrobras investiu na modernização das refinarias REPLAN e REVAP para aumentar a produção de Diesel R5 (diesel com conteúdo renovável). A taxa de utilização das refinarias operou em patamares elevados (93%), otimizando a rentabilidade do downstream frente às oscilações de preço do Brent no mercado internacional.

3. Transição Energética e Sustentabilidade (ESG)
Em conformidade com as metas de Net Zero, a Petrobras elevou para 11% do CAPEX total os investimentos em iniciativas de descarbonização e novas energias. A companhia foca em quatro frentes principais:

Hidrogênio Verde: Projetos piloto no Nordeste para eletrólise utilizando energia eólica offshore.

Captura e Armazenamento de Carbono (CCUS): A expansão do programa de reinjeção de CO2, que já é um dos maiores do mundo.

Energias Renováveis: Aquisição de ativos solares e eólicos em terra (onshore) para diversificar a matriz de geração interna.

Biocombustíveis: Aumento da capacidade de processamento de óleos vegetais para BioQAV (Combustível Sustentável de Aviação). A meta de intensidade de emissões de gases de efeito estufa no upstream foi reduzida para 15 kgCO2e/boe, consolidando a empresa entre as petroleiras mais eficientes do mundo em termos de pegada de carbono por barril produzido.

4. Governança e Riscos Estratégicos
A estrutura de governança foi reforçada com novos comitês de auditoria e conformidade, visando mitigar riscos políticos e regulatórios. Entre os principais desafios estratégicos identificados para 2025 estão:

Volatilidade Cambial: O impacto da oscilação do dólar nos custos operacionais.

Licenciamento Ambiental: A complexidade na obtenção de licenças para exploração na Margem Equatorial, vista como a nova fronteira exploratória.

Geopolítica: O impacto de conflitos globais nas cadeias de suprimento e logística internacional de derivados. A empresa reforçou seu compromisso com a transparência e a ética, mantendo canais diretos de diálogo com acionistas e a sociedade civil através de relatórios integrados de sustentabilidade.
"""
        * repetitions
    )


def main() -> None:
    config = ExperimentConfig()
    llm = build_llm(config.model)

    long_text = create_sample_text()
    run_experiment(long_text, llm, config)


if __name__ == "__main__":
    main()
