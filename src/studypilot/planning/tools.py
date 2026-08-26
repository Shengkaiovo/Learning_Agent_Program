from __future__ import annotations

import asyncio

from studypilot.planning.schemas import (
    GoalView,
    PlanningCommand,
    PlanningContext,
    PlanningResultItem,
    PlanningResultPayload,
    PlanningToolRequest,
    PlanningToolResult,
    SelfAssessmentView,
    StudyPlanView,
)
from studypilot.planning.service import PlanningService


class PlanningTool:
    """Single bounded LangGraph tool facade over explicit planning commands."""

    def __init__(self, service: PlanningService) -> None:
        self._service = service

    def context(self, *, user_id: str) -> PlanningContext:
        return self._service.context(user_id=user_id)

    async def invoke(
        self,
        request: PlanningToolRequest,
        *,
        user_id: str,
        context: PlanningContext | None = None,
    ) -> PlanningToolResult:
        if request.command is not PlanningCommand.CREATE_GOAL and context is None:
            context = await asyncio.to_thread(self.context, user_id=user_id)
        request = self._resolve_request(request, context=context or PlanningContext())
        command = request.command
        if command is PlanningCommand.CREATE_GOAL:
            if request.goal is None:
                raise ValueError("goal payload is required")
            goal = await self._service.create_goal(user_id=user_id, draft=request.goal)
            return _result(command, goal, "学习目标草案已保存, 等待用户确认。", True)
        if command is PlanningCommand.SHOW_GOAL:
            shown_goal = await self._service.show_goal(user_id=user_id, goal_id=request.goal_id)
            return _result(
                command, shown_goal, "已读取学习目标。" if shown_goal else "尚无学习目标。"
            )
        if command is PlanningCommand.CONFIRM_GOAL:
            if not request.goal_id:
                raise ValueError("goal_id is required")
            goal = await self._service.confirm_goal(user_id=user_id, goal_id=request.goal_id)
            return _result(command, goal, "学习目标已确认。")
        if command is PlanningCommand.SAVE_SELF_ASSESSMENT:
            if request.assessment is None:
                raise ValueError("assessment payload is required")
            assessment = await self._service.save_assessment(
                user_id=user_id, value=request.assessment
            )
            return _result(command, assessment, "用户自评已保存; 它不代表客观掌握度。")
        if command is PlanningCommand.SHOW_SELF_ASSESSMENT:
            if not request.goal_id:
                raise ValueError("goal_id is required")
            shown_assessment = await self._service.show_assessment(
                user_id=user_id,
                goal_id=request.goal_id,
            )
            return _result(
                command,
                shown_assessment,
                "已读取用户自评。" if shown_assessment else "尚无用户自评。",
            )
        if command is PlanningCommand.GENERATE_PLAN:
            if not request.goal_id:
                raise ValueError("goal_id is required")
            generated_plan = await self._service.generate_plan(
                user_id=user_id, goal_id=request.goal_id
            )
            return _result(command, generated_plan, "计划草案已生成, 等待用户确认。", True)
        if command is PlanningCommand.SHOW_PLAN:
            shown_plan = await self._service.show_plan(
                user_id=user_id,
                plan_id=request.plan_id,
                goal_id=request.goal_id,
            )
            return _result(
                command, shown_plan, "已读取学习计划。" if shown_plan else "尚无学习计划。"
            )
        if command is PlanningCommand.CONFIRM_PLAN:
            if not request.plan_id:
                raise ValueError("plan_id is required")
            plan = await self._service.confirm_plan(user_id=user_id, plan_id=request.plan_id)
            return _result(command, plan, "学习计划已确认并激活。")
        if command is PlanningCommand.UPDATE_PROGRESS:
            if not request.plan_id or not request.plan_item_id or not request.progress_status:
                raise ValueError("plan_id, plan_item_id and progress_status are required")
            plan = await self._service.update_progress(
                user_id=user_id,
                plan_id=request.plan_id,
                plan_item_id=request.plan_item_id,
                status=request.progress_status,
                feedback=request.feedback,
            )
            return _result(command, plan, "进度已根据用户明确报告更新。")
        raise ValueError(f"unsupported planning command: {command}")

    def _resolve_request(
        self, request: PlanningToolRequest, *, context: PlanningContext
    ) -> PlanningToolRequest:
        if request.command is PlanningCommand.CREATE_GOAL:
            return request
        goal_id = request.goal_id
        current_goal_commands = {
            PlanningCommand.CONFIRM_GOAL,
            PlanningCommand.SAVE_SELF_ASSESSMENT,
            PlanningCommand.GENERATE_PLAN,
        }
        if context.active_goal is not None and (
            goal_id is None or request.command in current_goal_commands
        ):
            goal_id = context.active_goal.goal_id
        plan_id = request.plan_id
        current_plan_commands = {
            PlanningCommand.CONFIRM_PLAN,
            PlanningCommand.UPDATE_PROGRESS,
        }
        if context.active_plan is not None and (
            plan_id is None or request.command in current_plan_commands
        ):
            plan_id = context.active_plan.plan_id
        assessment = request.assessment
        if assessment is not None and goal_id is not None:
            assessment = self._service.normalize_assessment(assessment, goal_id=goal_id)
        plan_item_id = request.plan_item_id
        progress_status = request.progress_status
        evidence = request.evidence_quote or ""
        if request.command is PlanningCommand.UPDATE_PROGRESS and context.active_plan is not None:
            next_items = context.active_plan.next_items
            if plan_item_id is None:
                matches = [item for item in next_items if item.title in evidence]
                if len(matches) == 1:
                    plan_item_id = matches[0].plan_item_id
                elif next_items and any(
                    marker in evidence for marker in ("第一个", "下一个", "当前项目")
                ):
                    plan_item_id = next_items[0].plan_item_id
            if progress_status is None:
                progress_status = _progress_status_from_evidence(evidence)
        return request.model_copy(
            update={
                "goal_id": goal_id,
                "plan_id": plan_id,
                "assessment": assessment,
                "plan_item_id": plan_item_id,
                "progress_status": progress_status,
            }
        )


def _result(
    command: PlanningCommand, value: object, message: str, confirmation: bool = False
) -> PlanningToolResult:
    return PlanningToolResult(
        command=command,
        success=value is not None,
        message=message,
        payload=_compact_payload(command, value),
        requires_confirmation=confirmation,
    )


def _compact_payload(command: PlanningCommand, value: object) -> PlanningResultPayload:
    if isinstance(value, GoalView):
        return PlanningResultPayload(
            goal_id=value.goal_id,
            title=value.title,
            status=value.status,
            deadline=value.deadline,
            weekly_minutes=value.weekly_minutes,
        )
    if isinstance(value, SelfAssessmentView):
        return PlanningResultPayload(
            goal_id=value.goal_id,
            assessment_id=value.assessment_id,
            status=value.status,
            overall_level=value.overall_level,
        )
    if isinstance(value, StudyPlanView):
        include_items = command in {PlanningCommand.GENERATE_PLAN, PlanningCommand.SHOW_PLAN}
        return PlanningResultPayload(
            goal_id=value.goal_id,
            assessment_id=value.assessment_id,
            plan_id=value.plan_id,
            status=value.status,
            version=value.version,
            total_estimated_minutes=value.total_estimated_minutes,
            target_end_date=value.target_end_date,
            item_count=len(value.items),
            items=(
                [
                    PlanningResultItem(
                        sequence=item.sequence,
                        title=item.title,
                        estimated_minutes=item.estimated_minutes,
                        status=item.status,
                    )
                    for item in value.items
                ]
                if include_items
                else []
            ),
        )
    return PlanningResultPayload()


def _progress_status_from_evidence(evidence: str) -> str | None:
    if any(marker in evidence for marker in ("完成", "学完")):
        return "completed"
    if any(marker in evidence for marker in ("跳过", "略过")):
        return "skipped"
    if any(marker in evidence for marker in ("卡住", "阻塞", "无法继续")):
        return "blocked"
    if any(marker in evidence for marker in ("开始", "进行中", "正在学")):
        return "in_progress"
    return None
