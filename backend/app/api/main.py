"""Main FastAPI application for the Enterprise RAG Platform."""

import os
import re
import time
import uuid

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.api.security import enforce_rate_limit, require_api_key
from app.api.upload import router as upload_router
from app.agents.rag_graph import run_rag_graph, resume_rag_graph
from app.agents.sql_agent import ask_sql_agent
from app.models.agent_models import SQLAgentResponse
from app.models.response_models import QuestionResponse
from app.rag.rag_chain import stream_rag
from app.uploader.upload_service import upload_pdf
from app.utils.logger import (
    logger,
    reset_request_id,
    set_request_id,
)

load_dotenv()

app = FastAPI(
    title="Enterprise RAG Platform",
    description=(
        "AI-powered document question answering system "
        "with authenticated API access."
    ),
    version="1.1.0",
)

app.include_router(upload_router)


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000,
        description="Question to ask the RAG or SQL system.",
    )
    session_id: str = Field(
        default="default",
        min_length=1,
        max_length=128,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        # Strip whitespace here. The RAG graph handles empty questions
        # and the endpoint converts its ValueError into HTTP 400.
        return value.strip()

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Session ID cannot be empty.")
        return value



class ApprovalResumeRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    approved: bool

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Session ID cannot be empty.")
        return value

def get_max_request_bytes() -> int:
    """Read the maximum accepted request size."""

    try:
        value = int(os.getenv("MAX_REQUEST_BYTES", "10485760"))
    except ValueError as error:
        raise RuntimeError(
            "MAX_REQUEST_BYTES must be a positive integer."
        ) from error

    if value < 1:
        raise RuntimeError("MAX_REQUEST_BYTES must be positive.")

    return value


@app.middleware("http")
async def request_observability_middleware(
    request: Request,
    call_next,
):
    """Attach a request ID, enforce body-size limits, and log requests."""

    supplied_id = request.headers.get("X-Request-ID", "").strip()

    if supplied_id and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", supplied_id):
        request_id = supplied_id
    else:
        request_id = str(uuid.uuid4())

    context_token = set_request_id(request_id)
    started = time.perf_counter()

    try:
        content_length = request.headers.get("content-length")

        if content_length:
            try:
                request_size = int(content_length)
            except ValueError:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                    headers={"X-Request-ID": request_id},
                )

            if request_size < 0:
                return JSONResponse(
                    status_code=400,
                    content={"detail": "Invalid Content-Length header."},
                    headers={"X-Request-ID": request_id},
                )

            if request_size > get_max_request_bytes():
                logger.warning(
                    "Request body size limit exceeded",
                    extra={"event": "request_size_rejected"},
                )
                return JSONResponse(
                    status_code=413,
                    content={
                        "detail": "Request body exceeds the configured size limit."
                    },
                    headers={"X-Request-ID": request_id},
                )

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id

        logger.info(
            "HTTP request completed",
            extra={
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(
                    (time.perf_counter() - started) * 1000,
                    2,
                ),
                "client_ip": (
                    request.client.host
                    if request.client is not None
                    else "unknown"
                ),
            },
        )

        return response

    except Exception:
        logger.exception(
            "HTTP request failed",
            extra={
                "event": "http_request_error",
                "method": request.method,
                "path": request.url.path,
            },
        )
        raise

    finally:
        reset_request_id(context_token)


def is_gemini_rate_limited(error: Exception) -> bool:
    """Identify Gemini API quota and rate-limit errors."""

    status_code = getattr(error, "status_code", None)
    error_code = getattr(error, "code", None)
    error_message = str(error).upper()

    return (
        status_code == 429
        or error_code == 429
        or "429" in error_message
        or "RESOURCE_EXHAUSTED" in error_message
    )


def is_gemini_unavailable(error: Exception) -> bool:
    """Identify temporary Gemini service availability errors."""

    status_code = getattr(error, "status_code", None)
    error_code = getattr(error, "code", None)
    error_message = str(error).upper()

    return (
        status_code == 503
        or error_code == 503
        or "503" in error_message
        or "UNAVAILABLE" in error_message
    )


@app.get("/")
def root():
    logger.info(
        "Root endpoint accessed",
        extra={"event": "root_access"},
    )
    return {"message": "Enterprise RAG Platform API is running!"}


@app.get("/health")
def health():
    """Basic application health check."""

    return {
        "status": "healthy",
        "service": "Enterprise RAG Platform",
    }


@app.post(
    "/ask",
    response_model=QuestionResponse,
    dependencies=[
        Depends(require_api_key),
        Depends(enforce_rate_limit),
    ],
)
def ask_question(request: QuestionRequest):
    logger.info(
        "RAG question received",
        extra={"event": "rag_question"},
    )

    try:
        result = run_rag_graph(
            question=request.question,
            session_id=request.session_id,
        )

        logger.info(
            "RAG answer generated",
            extra={"event": "rag_success"},
        )

        return QuestionResponse(
            question=request.question,
            answer=result["answer"],
            sources=result["sources"],
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "Error while processing RAG question",
            extra={"event": "rag_failure"},
        )

        if is_gemini_rate_limited(error):
            raise HTTPException(
                status_code=429,
                detail="Gemini API quota exceeded. Please retry after your quota resets.",
            ) from error

        if is_gemini_unavailable(error):
            raise HTTPException(
                status_code=503,
                detail="AI service is temporarily unavailable. Please try again later.",
            ) from error

        raise HTTPException(
            status_code=500,
            detail="Unable to process your question due to an internal error.",
        ) from error


@app.post(
    "/ask/approval",
    dependencies=[
        Depends(require_api_key),
        Depends(enforce_rate_limit),
    ],
)
def ask_question_with_approval(request: QuestionRequest):
    """Generate a RAG answer and pause until a human approves it."""

    try:
        result = run_rag_graph(
            question=request.question,
            session_id=request.session_id,
            require_approval=True,
        )

        interruptions = result.get("__interrupt__", [])
        if interruptions:
            interruption = interruptions[0]
            approval_data = getattr(interruption, "value", {})
            return {
                "status": "pending_approval",
                "session_id": request.session_id,
                "approval": approval_data,
            }

        return {
            "status": "completed",
            "session_id": request.session_id,
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.exception("Approval-enabled RAG request failed")
        if is_gemini_rate_limited(error):
            raise HTTPException(status_code=429, detail="Gemini API quota exceeded.") from error
        if is_gemini_unavailable(error):
            raise HTTPException(status_code=503, detail="AI service is temporarily unavailable.") from error
        raise HTTPException(status_code=500, detail="Unable to process approval-enabled request.") from error


@app.post(
    "/ask/approval/resume",
    dependencies=[
        Depends(require_api_key),
        Depends(enforce_rate_limit),
    ],
)
def resume_question_with_approval(request: ApprovalResumeRequest):
    """Resume a paused RAG request after an approval decision."""

    try:
        result = resume_rag_graph(
            session_id=request.session_id,
            approved=request.approved,
        )

        return {
            "status": result.get("approval_status", "completed"),
            "session_id": request.session_id,
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
        }

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception:
        logger.exception("RAG approval resume failed")
        raise HTTPException(
            status_code=500,
            detail="Unable to resume the approval workflow.",
        )


@app.post(
    "/ask/stream",
    dependencies=[
        Depends(require_api_key),
        Depends(enforce_rate_limit),
    ],
)
def stream_question(request: QuestionRequest):
    logger.info(
        "Streaming question received",
        extra={"event": "rag_stream"},
    )

    return StreamingResponse(
        stream_rag(
            question=request.question,
            session_id=request.session_id,
        ),
        media_type="text/plain",
    )


@app.post(
    "/upload",
    dependencies=[
        Depends(require_api_key),
        Depends(enforce_rate_limit),
    ],
)
def upload_document(file: UploadFile = File(...)):
    try:
        result = upload_pdf(file)

        logger.info(
            "Document uploaded",
            extra={"event": "document_upload"},
        )

        return {
            "message": "Document indexed successfully",
            "filename": result["filename"],
            "chunks_added": result["chunks"],
        }

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Document upload failed",
            extra={"event": "document_upload_failure"},
        )

        raise HTTPException(
            status_code=500,
            detail="Document upload failed.",
        )


@app.post(
    "/ask/sql",
    response_model=SQLAgentResponse,
    dependencies=[
        Depends(require_api_key),
        Depends(enforce_rate_limit),
    ],
)
def ask_sql_question(request: QuestionRequest):
    """Answer a database analytics question using read-only SQL tools."""

    try:
        return ask_sql_agent(request.question)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception(
            "SQL agent request failed",
            extra={"event": "sql_agent_failure"},
        )

        if is_gemini_rate_limited(error):
            raise HTTPException(
                status_code=429,
                detail="Gemini API quota exceeded. Please retry after your quota resets.",
            ) from error

        if is_gemini_unavailable(error):
            raise HTTPException(
                status_code=503,
                detail="AI service is temporarily unavailable. Please try again later.",
            ) from error

        raise HTTPException(
            status_code=500,
            detail="Unable to process the SQL analytics request.",
        ) from error
