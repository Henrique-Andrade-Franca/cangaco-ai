
# Changelog

## [0.1.0] - 2026-12-05

### Adicionado
- Estrutura inicial modular do projeto.
- Configuração centralizada com Pydantic Settings.
- Sistema de logging com saída em arquivo e console.
- Exceções personalizadas da aplicação.
- Validação inicial de arquivos PDF e tamanho máximo de 50 MB.
- Dependências iniciais de execução e desenvolvimento.
- Ambiente virtual Python 3.12.

### Interface
- Implementada interface inicial com Streamlit.
- Criada navegação lateral entre quatro páginas.
- Implementada página inicial.
- Criadas páginas provisórias para assistente, base de conhecimento e componentes.

### Identidade visual
- Adicionado o logotipo oficial do Cangaço no Espaço.
- Criada folha de estilos CSS personalizada.
- Aplicada paleta visual baseada na identidade do projeto.

### Componentes visuais
- Criado componente reutilizável de cabeçalho.
- Criado componente reutilizável de cartão informativo.
- Integrados os componentes à página inicial.
- Padronizados os cabeçalhos das quatro páginas.

### Base de conhecimento — processamento inicial
- Adicionada a dependência PyMuPDF para leitura de PDFs.
- Implementada a extração de texto de arquivos PDF, preservando a numeração das páginas.
- Implementada a divisão dos textos em chunks com sobreposição configurável.
- Adicionadas validações de formato, tamanho e parâmetros de chunking.
- Criados nove testes automatizados para extração e divisão de textos.
- Configurado o `pytest.ini` para descoberta dos módulos do projeto.
- Corrigida a organização de imports identificada pelo Ruff.