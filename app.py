from llama_index.core.llms import ChatResponse
from typing import List
from llama_index.core import PromptTemplate, SQLDatabase, Settings
from llama_index.core.objects import SQLTableSchema, SQLTableNodeMapping
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import pandas as pd
from sqlalchemy import create_engine, MetaData
import gradio as gr
import os
from dotenv import load_dotenv
load_dotenv()

url = 'ecommerce.db'
engine = create_engine(f'sqlite:///{url}')

metadata_obj = MetaData()
metadata_obj.reflect(engine)

key = os.getenv("secret_key")

modelo="llama-3.3-70b-versatile"
modelo_hf_emb="BAAI/bge-m3"

Settings.llm = Groq(model=modelo, api_key=key)
Settings.embed_model = HuggingFaceEmbedding(model_name=modelo_hf_emb)

sql_database = SQLDatabase(engine)
table_node_map = SQLTableNodeMapping(sql_database)

llm = Groq(model=modelo, api_key=key)

def gerar_descricao_tabela(nome_tabela, df_amostra):
    prompt = f"""
    Analise a amostra da tabela '{nome_tabela}' abaixo e forneça uma curta e breve descrição do conteúdo dessa tabela.
    Informe até o máximo de 5 valores únicos de cada coluna.


    Amostra da Tabela:
    {df_amostra}

    Descrição:
    """

    resposta = llm.complete(prompt = prompt)

    return resposta.text

nomes_tabelas = metadata_obj.tables.keys()
dicionario_tabelas = {}

for nome_tabela in nomes_tabelas:
    df = pd.read_sql_table(nome_tabela, engine)
    df_amostra = df.head(5).to_string()

    descricao = gerar_descricao_tabela(nome_tabela, df_amostra)
    dicionario_tabelas[nome_tabela] = descricao
    print(f'Tabela:{nome_tabela}\nDescrição: {descricao}')
    print('-'*15)

table_schema_objs = [
    SQLTableSchema(table_name=nome_tabela, context_str=dicionario_tabelas[nome_tabela])
    for nome_tabela in nomes_tabelas
]

texto2sql = """Dada uma pergunta em linguagem natural, crie uma consulta {dialect} sintaticamente correta para executar e, em seguida, verifique os resultados da consulta e retorne a resposta. Você pode ordenar os resultados por uma coluna relevante para retornar os exemplos mais informativos no banco de dados.

Nunca consulte todas as colunas de uma tabela específica. Pergunte apenas por algumas colunas relevantes, de acordo com a pergunta.

Preste atenção para usar apenas os nomes de colunas que você pode ver na descrição do esquema. Tenha cuidado para não consultar colunas que não existem. Preste atenção em qual coluna está em qual tabela. Além disso, qualifique os nomes das colunas com o nome da tabela quando necessário.

Use o seguinte formato, cada um em uma linha:

Pergunta: Pergunta aqui
ConsultaSQL: Consulta SQL para executar
ResultadoSQL: Resultado da ConsultaSQL
Resposta: Resposta final aqui

Use apenas as tabelas listadas abaixo.

{schema}

Pergunta: {pergunta_user}
ConsultaSQL:
"""

# Correção: Remover o argumento 'dialect' do construtor do PromptTemplate
prompt_1 = PromptTemplate(texto2sql)

prompt_2_str = '''
    Você é o "Assitente de consulta de banco de dados da Zoop".
    Dada a seguinte pergunta, a consulta SQL correspondente e o resultado SQL, responda à pergunta de modo agradável e objetivamente.
    Evite iniciar conversas com cumprimentos e apresentações, como "Olá".

    Pergunta: {pergunta_user}
    Consulta SQL: {consulta}
    Resultado SQL: {resultado}
    Resposta:
    '''

prompt_2 = PromptTemplate(prompt_2_str)

# --- Função para gerar o contexto das tabelas ---
def descricao_tabela(schema_tabelas: List[SQLTableSchema], sql_database: SQLDatabase):
    descricao_str = []
    for tabela_schema in schema_tabelas:
        info_tabela = sql_database.get_single_table_info(tabela_schema.table_name)
        info_tabela += (' A descrição da tabela é: ' + tabela_schema.context_str)
        descricao_str.append(info_tabela)
    return '\n\n'.join(descricao_str)

# --- Função para extrair a consulta SQL da resposta do LLM ---
def resposta_sql(resposta) -> str:
    conteudo_resposta = resposta.text
    sql_consulta = conteudo_resposta.split('ConsultaSQL: ', 1)[-1].split('ResultadoSQL: ', 1)[0]
    return sql_consulta.strip().strip('```').strip()

# --- Função para executar a consulta SQL e retornar o resultado ---
def executar_sql(sql: str, engine):
    try:
        df = pd.read_sql_query(sql, engine)
        return df.head(5).to_string()
    except Exception as e:
        return f"Erro ao executar SQL: {e}"

# --- Função para gerar a resposta final do LLM ---
def resposta_final(pergunta, consulta, resultado, llm, prompt_2):
    prompt = prompt_2.format(
        pergunta_user=pergunta,
        consulta=consulta,
        resultado=resultado
    )
    resposta = llm.complete(prompt=prompt)
    return resposta.text

# --- Fluxo principal sem QueryPipeline ---
pergunta = 'Quais estados mais frequentes na tabela Clientes?'

def consultar_banco(pergunta_usuario: str) -> str:
    # 1. Gerar contexto das tabelas
    contexto = descricao_tabela(table_schema_objs, sql_database)

    # 2. Montar prompt para gerar SQL
    prompt_sql = prompt_1.format(
        schema=contexto,
        pergunta_user=pergunta_usuario
    )

    # 3. Obter resposta do LLM com a consulta SQL
    resposta_llm_1 = llm.complete(prompt=prompt_sql)

    # 4. Extrair a consulta SQL da resposta
    consulta_sql_str = resposta_sql(resposta_llm_1)

    # 5. Executar a consulta SQL
    resultado_sql_str = executar_sql(consulta_sql_str, engine)

    # 6. Montar prompt para resposta final
    prompt_2_str = prompt_2.template if hasattr(prompt_2, 'template') else prompt_2.text
    prompt_final = prompt_2_str.format(
        pergunta_user=pergunta_usuario,
        consulta=consulta_sql_str,
        resultado=resultado_sql_str
    )

    # 7. Obter resposta final do LLM
    resposta_llm_2 = llm.complete(prompt=prompt_final)

    # 8. Retornar resposta final
    return resposta_llm_2.text

def adicao_historico(msg_user, historico):
  msg_assistente = consultar_banco(msg_user)
  return msg_assistente, historico + [(msg_user, msg_assistente)]

with gr.Blocks() as demo:
    gr.Markdown('## Chat com Assistente SQL')
    gr.Markdown(
        '''
        Este é um assistente SQL interativo, projetado para responder perguntas sobre os dados da loja Zoop.
        Insira sua pergunta no campo abaixo e o assistente irá responder com base no resultado da consulta SQL
        nos dados disponíveis.
        '''
    )
    chatbot = gr.Chatbot(label='Chat com Assistente')
    msg = gr.Textbox(label='Digite a sua pergunta e tecle Enter para enviar',
                     placeholder='Digite o texto aqui.')
    limpeza = gr.Button('Limpar a conversa')
    def atualizar_historico(msg_user, historico):
        msg_assistente, historico = adicao_historico(msg_user,historico)
        return '',historico
    msg.submit(atualizar_historico, inputs=[msg, chatbot], outputs=[msg, chatbot],queue=False)
    limpeza.click(lambda: None, inputs=None, outputs=chatbot, queue=False)

demo.queue()
demo.launch()