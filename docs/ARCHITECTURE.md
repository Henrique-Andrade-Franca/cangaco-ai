
# Arquitetura

## Visão geral

O Cangaço AI utiliza uma arquitetura modular monolítica,
com separação de responsabilidades.

## Módulos principais

- `config/`: configurações centralizadas.
- `core/`: funcionalidades fundamentais, logging, segurança e exceções.
- `frontend/`: interface da aplicação.
- `ai/`: integração com modelos de IA.
- `rag/`: processamento e recuperação de documentos.
  - `extraction.py`: extração de texto de documentos PDF,
    preservando a numeração das páginas.
  - `chunking.py`: divisão dos textos extraídos em blocos
    menores, com sobreposição configurável.
  - `embeddings.py`: geração de embeddings multilíngues
    para consultas e trechos documentais, utilizando o
    modelo `intfloat/multilingual-e5-small`.
- `documents/`: gerenciamento de documentos.
- `components/`: gerenciamento de componentes eletrônicos.
- `database/`: persistência de dados.
- `integrations/`: integrações externas.
- `tests/`: testes automatizados.
- `docs/`: documentação técnica.

## Configurações

As configurações são gerenciadas por Pydantic Settings,
com suporte a variáveis de ambiente prefixadas por
`CANGACO_AI_`.

## Logging

Os registros são enviados ao console e ao arquivo
`data/cangaco_ai.log`, com rotação de arquivos.

## Segurança

A validação inicial de documentos permite arquivos PDF
com tamanho máximo de 50 MB.
