from __future__ import annotations

from studypilot.execution.schemas import (
    ExecutionCommand,
    ExecutionResultPayload,
    ExecutionToolRequest,
    ExecutionToolResult,
    LearningSessionView,
)
from studypilot.execution.service import ExecutionService
from studypilot.rag.schemas import RAGStatus


class ExecutionTool:
    """Single bounded LangGraph tool facade for learning execution."""

    def __init__(self, service: ExecutionService) -> None:
        self._service = service

    async def invoke(
        self,
        request: ExecutionToolRequest,
        *,
        user_id: str,
        run_id: str,
        current_message: str,
    ) -> ExecutionToolResult:
        command = request.command
        if command is ExecutionCommand.START_SESSION:
            session = await self._service.start_session(
                user_id=user_id, run_id=run_id, plan_item_id=request.plan_item_id
            )
            return _result(command, session, "学习会话已开始。")
        if command is ExecutionCommand.SHOW_SESSION:
            shown = await self._service.show_session(user_id=user_id, session_id=request.session_id)
            return _result(command, shown, "已读取学习会话。" if shown else "尚无学习会话。")
        if command is ExecutionCommand.STUDY:
            if request.question is None:
                raise ValueError("question is required")
            session, rag_result = await self._service.study(
                user_id=user_id,
                session_id=request.session_id,
                question=request.question,
            )
            return ExecutionToolResult(
                command=command,
                success=rag_result.status is not RAGStatus.FAILED,
                message=f"学习检索完成: {rag_result.status.value}。",
                payload=_payload(session),
                rag_result=rag_result,
            )
        if command is ExecutionCommand.RECORD_REFLECTION:
            if request.reflection is None:
                raise ValueError("reflection is required")
            session = await self._service.record_reflection(
                user_id=user_id,
                session_id=request.session_id,
                reflection=request.reflection,
                source_message=current_message,
            )
            return _result(command, session, "本次学习反思已记录。")
        if command is ExecutionCommand.END_SESSION:
            if request.outcome is None or request.evidence_quote is None:
                raise ValueError("outcome and evidence_quote are required")
            ended = await self._service.end_session(
                user_id=user_id,
                session_id=request.session_id,
                outcome=request.outcome,
                evidence_quote=request.evidence_quote,
                source_message=current_message,
            )
            return _result(command, ended, f"学习会话已结束: {ended.status.value}。")
        raise ValueError(f"unsupported execution command: {command}")


def _result(
    command: ExecutionCommand,
    session: LearningSessionView | None,
    message: str,
) -> ExecutionToolResult:
    return ExecutionToolResult(
        command=command,
        success=session is not None,
        message=message,
        payload=_payload(session) if session is not None else ExecutionResultPayload(),
    )


def _payload(session: LearningSessionView) -> ExecutionResultPayload:
    return ExecutionResultPayload(
        session_id=session.session_id,
        goal_id=session.goal_id,
        plan_id=session.plan_id,
        plan_item_id=session.plan_item_id,
        item_title=session.item_title,
        session_status=session.status,
    )
