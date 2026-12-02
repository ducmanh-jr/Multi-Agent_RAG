"""Chat Sessions APIRouter extracted from main/api/app.py."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from core import db

router = APIRouter(tags=["sessions"])


class RenameSessionRequest(BaseModel):
    title: str


@router.get("/api/sessions")
def list_chat_sessions():
    return {"sessions": db.list_sessions()}


@router.get("/api/sessions/{session_id}")
def get_chat_session(session_id: str):
    sess = db.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    runs = db.get_session_runs(session_id)
    return {"session": sess, "runs": runs}


@router.post("/api/sessions/{session_id}/rename")
@router.patch("/api/sessions/{session_id}")
def rename_chat_session(session_id: str, req: RenameSessionRequest):
    new_title = req.title.strip()
    if not new_title:
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    ok = db.rename_session(session_id, new_title)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"status": "success", "session_id": session_id, "title": new_title}


@router.delete("/api/sessions/{session_id}")
def delete_chat_session(session_id: str):
    ok = db.delete_session(session_id)
    return {"status": "success", "deleted": ok}


@router.delete("/api/sessions")
def clear_all_chat_sessions():
    deleted = db.clear_all_sessions()
    return {"status": "success", "deleted_count": deleted}
