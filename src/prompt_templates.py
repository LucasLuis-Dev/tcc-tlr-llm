# src/prompt_templates.py


def get_zero_shot_prompt(req_text: str, test_text: str) -> str:
    """
    Retorna o template de prompt Zero-shot estruturado.
    A instrução de sistema define o papel da IA e a tarefa de forma objetiva.
    """
    prompt = f"""Você é um engenheiro de software sênior responsável por manter a matriz de rastreabilidade de um sistema médico (iTrust). 
Sua tarefa é identificar se existe um elo de rastreabilidade (Traceability Link) entre um Requisito de Software e uma Classe Java (Código-Fonte).

Existe uma ligação direta e semântica entre eles? A classe Java apresentada implementa, valida ou apoia diretamente o requisito apresentado?

[Requisito]:
{req_text}

[Código da Classe Java]:
{test_text}

Responda APENAS com a palavra SIM ou NÃO."""
    return prompt


def get_few_shot_prompt(req_text: str, test_text: str) -> str:
    """
    Retorna o template de prompt Few-shot.
    Injeta exemplos prévios (um positivo e um negativo) extraídos do próprio domínio 
    para ensinar à IA o padrão de decisão esperado antes de avaliar o dado real.
    """
    prompt = f"""Você é um engenheiro de software sênior responsável por manter a matriz de rastreabilidade de um sistema médico (iTrust). 
Sua tarefa é identificar se existe um elo de rastreabilidade (Traceability Link) entre um Requisito de Software e uma Classe Java (Código-Fonte). 
Abaixo estão dois exemplos de como você deve classificar, seguidos pelo caso real que você deve avaliar.

=== EXEMPLO 1 (COM LIGAÇÃO) ===
[Requisito]: O sistema deve permitir que o administrador registre um novo paciente com dados básicos.
[Código da Classe Java]: public class PatientDAO {{ public long addEmptyPatient() throws DBException {{ ... }} }}
Resposta: SIM

=== EXEMPLO 2 (SEM LIGAÇÃO) ===
[Requisito]: O sistema deve exibir o histórico de prescrições do paciente na tela principal.
[Código da Classe Java]: public class AuthDAO {{ public boolean authenticate(long mid, String password) {{ ... }} }}
Resposta: NÃO

=== CASO REAL A AVALIAR ===
Existe uma ligação direta e semântica entre o requisito e a classe Java abaixo? A classe implementa, valida ou apoia diretamente este requisito?

[Requisito]:
{req_text}

[Código da Classe Java]:
{test_text}

Responda APENAS com a palavra SIM ou NÃO."""
    return prompt


def get_cot_prompt(req_text: str, test_text: str) -> str:
    """
    Retorna o template de prompt Chain-of-Thought (CoT).
    Instrui o modelo a raciocinar passo a passo antes de emitir a decisão final,
    concluindo com SIM ou NÃO na última linha.
    """
    prompt = f"""Você é um engenheiro de software sênior responsável por manter a matriz de rastreabilidade de um sistema médico (iTrust). 
Avalie se há ligação de rastreabilidade (Traceability Link) entre o Requisito e a Classe Java (Código-Fonte) abaixo.

Passo 1: Analise os conceitos-chave e a funcionalidade esperada no requisito.
Passo 2: Analise o objetivo, os métodos e os atributos do código-fonte da classe Java.
Passo 3: Conclua se há implementação, validação ou apoio direto entre a classe Java e o requisito.

[Requisito]:
{req_text}

[Código da Classe Java]:
{test_text}

Explique brevemente o raciocínio e, na última linha, responda APENAS com a palavra SIM ou NÃO."""
    return prompt

