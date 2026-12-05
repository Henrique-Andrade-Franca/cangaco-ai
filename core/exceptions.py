
class CangacoAIError(Exception):
    """Exceção base da aplicação."""


class ConfigurationError(CangacoAIError):
    """Erro relacionado às configurações."""


class DocumentProcessingError(CangacoAIError):
    """Erro durante o processamento de documentos."""


class RetrievalError(CangacoAIError):
    """Erro durante a recuperação de informações."""


class ProviderError(CangacoAIError):
    """Erro relacionado ao provedor de IA."""
