import asyncio
import os
import ssl
from typing import Any, List, Dict

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from langchain_community.embeddings import OllamaEmbeddings
from langchain_tavily import TavilyCrawl, TavilyMap, TavilyExtract

from logger import Colors, log_error, log_warning, log_info, log_success, log_header

load_dotenv()

tavily_crawler = TavilyCrawl()
tavily_map = TavilyMap(max_depth=3, max_breadth=5, max_limit=500)
tavily_extract = TavilyExtract()
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",   # or "mxbai-embed-large"
    base_url="http://localhost:11434"
)
vector_store = PineconeVectorStore(index_name=os.environ['INDEX_NAME'], embedding=embeddings)
def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split URLs into chunks of specified size."""
    chunks = []
    for i in range(0, len(urls), chunk_size):
        chunk = urls[i : i + chunk_size]
        chunks.append(chunk)
    return chunks

async def extract_batch(urls: List[str], batch_num: int) -> List[Dict[str, Any]]:
    """Extract documents from a batch of URLs."""
    try:
        log_info(
            f"🔄 TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs.",
            Colors.BLUE,
        )
        docs = await tavily_extract.ainvoke(
            input={"urls": urls, "extract_depth": "advanced"}
        )
        extracted_docs_count = len(docs.get("results", []))
        if extracted_docs_count > 0:
            log_success(
                f"TavilyExtract: Completed batch {batch_num} - extracted {extracted_docs_count} documents"
            )
        else:
            log_error(
                f"TavilyExtract: Batch {batch_num} failed to extract any documents, {docs}"
            )
        return docs
    except Exception as e:
        log_error(f"TavilyExtract: Failed to extract batch {batch_num} - {e}")
        return []

async def async_extract(url_batches: List[List[str]]):
    log_header("DOCUMENT EXTRACTION PHASE")
    log_info(
        f"🔧 TavilyExtract: Starting concurrent extraction of {len(url_batches)} batches",
        Colors.DARKCYAN,
    )

    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]

    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Filter out exceptions and flatten results
    all_pages = []
    failed_batches = 0
    for result in results:
        if isinstance(result, Exception):
            log_error(f"TavilyExtract: Batch failed with exception - {result}")
            failed_batches += 1
        else:
            for extracted_page in result["results"]:  # type: ignore
                document = Document(
                    page_content=extracted_page["raw_content"],
                    metadata={"source": extracted_page["url"]},
                )
                all_pages.append(document)

    log_success(
        f"TavilyExtract: Extraction complete! Total pages extracted: {len(all_pages)}"
    )
    if failed_batches > 0:
        log_warning(f"TavilyExtract: {failed_batches} batches failed during extraction")

    return all_pages

async def index_documents_async(documents: List[Document], batch_size: int = 50) :
    log_header("Vector Storage Phase")
    log_info(f"VectorStore Indexing: Preparing to add {len(documents)} to a VectorStore...", Colors.DARKCYAN)
    batches = [
        documents[i: i+batch_size] for i in range (0, len(documents), batch_size)
    ]
    log_info(f"Splitting into {len(batches)} chunks each with batch size {batch_size}...", Colors.PURPLE)

    async def add_batch(batch: List[Document], batch_num):
        try:
            await (vector_store.aadd_documents(batch))
            log_success(f"VectorStore Indexing Added {batch_num}/{len(batch)} to VectorStore")
        except Exception as e:
            log_error(f"Failed to add {batch_num} to VectorStore: {e}")
            return False
        return True
    tasks = [add_batch(batch, i + 1) for i, batch in enumerate(batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    successful = sum(1 for result in results if result is True)

    if successful == len(batches):
        log_success(
            f"VectorStore Indexing: All batches processed successfully! ({successful}/{len(batches)})"
        )
    else:
        log_warning(
            f"VectorStore Indexing: Processed {successful}/{len(batches)} batches successfully"
        )

async def main():
    log_info("Crawling Langchain Documentation...", Colors.PURPLE)
    url = "https://python.langchain.com/"
    site_map = tavily_map.invoke("https://python.langchain.com/")
    url_batches = chunk_urls(list(site_map["results"]), chunk_size=20)
    all_docs = await async_extract(url_batches)
    log_success(f"Crawled {len(all_docs)} documents.")
    log_info("Chunking documents...", Colors.PURPLE)
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    splitted_docs = text_splitter.split_documents(all_docs)
    log_success(f"Chunked {len(splitted_docs)} documents ")
    await index_documents_async(splitted_docs, batch_size=500)
    log_header("PIPELINE COMPLETE")
    log_success("🎉 Documentation ingestion pipeline finished successfully!")
    log_info("📊 Summary:", Colors.BOLD)
    log_info(f"   • URLs mapped: {len(site_map['results'])}")
    log_info(f"   • Documents extracted: {len(all_docs)}")
    log_info(f"   • Chunks created: {len(splitted_docs)}")


if __name__ == "__main__":
    asyncio.run(main())