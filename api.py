import logging
import tempfile

from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    HTTPException,
    UploadFile,
    File,
    Request
)

from fastapi.middleware.cors import CORSMiddleware

from starlette.concurrency import run_in_threadpool

from enterprise_service import EnterpriseService

from api_models import (
    QuestionRequest,
    QuestionResponse,
    DocumentResponse,
    UploadResponse,
    DeleteResponse,
    HealthResponse
)


logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    )
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):

    logger.info(
        "Initialising enterprise service..."
    )

    app.state.service = await run_in_threadpool(
        EnterpriseService
    )

    logger.info(
        "API startup complete."
    )

    yield

    app.state.service = None

    logger.info(
        "API shutdown complete."
    )


app = FastAPI(
    title="Intelligent Document QA API",
    description=(
        "Multi-document retrieval-augmented "
        "generation with factual verification, "
        "citations and security guardrails."
    ),
    version="1.0.0",
    lifespan=lifespan
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=False,
    allow_methods=[
        "GET",
        "POST",
        "DELETE"
    ],
    allow_headers=["Content-Type"]
)


def get_service(request: Request):

    return request.app.state.service


@app.get("/")
def root():

    return {
        "application": "Intelligent Document QA",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs"
    }


@app.get(
    "/health",
    response_model=HealthResponse
)
def health(request: Request):

    service = get_service(request)

    with service.lock:

        return {
            "status": "healthy",
            "documents": service.manager.count(),
            "indexed_chunks": len(
                service.multi_retriever.chunks
            )
        }


@app.get(
    "/documents",
    response_model=list[DocumentResponse]
)
def list_documents(request: Request):

    service = get_service(request)

    return service.list_documents()


@app.post(
    "/documents/upload",
    response_model=UploadResponse
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...)
):

    service = get_service(request)

    filename = (
        file.filename or ""
    ).replace("\\", "/").split("/")[-1]

    try:

        if not filename.lower().endswith(".pdf"):

            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported."
            )

        if len(filename) > 200:

            raise HTTPException(
                status_code=400,
                detail="Filename is too long."
            )

        with tempfile.TemporaryDirectory() as directory:

            file_path = Path(directory) / filename

            total_bytes = 0

            with open(file_path, "wb") as output:

                while True:

                    block = await file.read(
                        1024 * 1024
                    )

                    if not block:
                        break

                    total_bytes += len(block)

                    if total_bytes > service.MAX_FILE_SIZE:

                        raise HTTPException(
                            status_code=413,
                            detail="PDF exceeds 10 MB limit."
                        )

                    output.write(block)

            result = await run_in_threadpool(
                service.add_document,
                file_path
            )

            logger.info(
                "Document upload status: %s",
                result["status"]
            )

            return result

    except HTTPException:

        raise

    except (ValueError, FileNotFoundError) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Document upload failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process the document."
        )

    finally:

        await file.close()


@app.delete(
    "/documents/{document_id}",
    response_model=DeleteResponse
)
def delete_document(
    document_id: str,
    request: Request
):

    service = get_service(request)

    try:

        result = service.delete_document(
            document_id
        )

        logger.info("Document deleted.")

        return result

    except KeyError:

        raise HTTPException(
            status_code=404,
            detail="Document not found."
        )

    except Exception:

        logger.exception(
            "Document deletion failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to delete the document."
        )


@app.post(
    "/ask",
    response_model=QuestionResponse
)
def ask_question(
    payload: QuestionRequest,
    request: Request
):

    service = get_service(request)

    question = payload.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    if payload.document_ids == []:

        raise HTTPException(
            status_code=400,
            detail="Select at least one document."
        )

    try:

        result = service.ask(
            question=question,
            document_ids=payload.document_ids
        )

        logger.info(
            "Question processed | status=%s",
            result.get("status")
        )

        return result

    except (ValueError, KeyError) as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        logger.exception(
            "Question processing failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process the question."
        )