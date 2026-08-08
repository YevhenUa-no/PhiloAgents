from langchain_openai import OpenAIEmbeddings

EmbeddingsModel = OpenAIEmbeddings


def get_embedding_model(
    model_id: str,
    device: str = "cpu",
) -> EmbeddingsModel:
    """Gets an instance of an OpenAI embedding model.

    Args:
        model_id (str): The ID/name of the OpenAI embedding model to use
        device (str): Ignored for OpenAI, kept for interface compatibility

    Returns:
        EmbeddingsModel: A configured OpenAI embeddings model instance
    """
    return OpenAIEmbeddings(model=model_id)
