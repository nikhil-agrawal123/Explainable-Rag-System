from app.models.schemas import ChunkRecord
from app.pipeline.reranker import rerank
from app.pipeline.stage_2_decomposition import QueryDecompositionPipeline
from app.pipeline.stage_3_retrieval import MultiQueryRetrievalPipeline
from app.pipeline.stage_4_local_graph import KnowledgeGraphBuilder

K_PER_QUERY = 5


def retrieve_context(query: str, user_id: str, hybrid: bool = False) -> tuple[list[str], list[ChunkRecord]]:
    """Decompose the query, retrieve chunks for each sub-query, and rerank them against the original query."""
    sub_queries = QueryDecompositionPipeline().decompose_query(query)
    retrieval = MultiQueryRetrievalPipeline()
    retrieve = retrieval.retrieve_hybrid if hybrid else retrieval.retrieve_documents
    chunks = retrieve(sub_queries, k_per_query=K_PER_QUERY, user_id=user_id)
    return sub_queries, rerank(query, chunks)


def build_query_graph(chunks: list[ChunkRecord]) -> KnowledgeGraphBuilder:
    """Build the evidence graph for the retrieved chunks and drop isolated nodes."""
    builder = KnowledgeGraphBuilder()
    builder.build_graph(chunks)
    builder.prune_graph(min_edge_weight=1)
    return builder
