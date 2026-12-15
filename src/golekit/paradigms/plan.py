"""Plan a task, execute each step, check the outcome and write the answer."""

from typing import Any

from pydantic import BaseModel

from .._json import OutputSchema
from ..errors import ConfigError, MaxStepsError
from ..protocols import ModelClient, StepContext
from ..protocols.types import Action, CallModel, Finish, Message, RunState
from ._shared import (
    ModelRef,
    client_of,
    hidden,
    leading_system,
    model_source,
    numbered,
    restart,
    with_request,
)
from .auto import Auto

_MAX_STEPS = 8
_CARRY = 2000
# The run's action budget (max_steps) is shared out between the plan's steps. Two actions
# are always kept back for the answer call and the Finish that follows it, and a plan is
# sized on the assumption that a step calls tools twice: model, tool, model, tool, model.
_RESERVE = 2
_PER_STEP = 5
# Tool results shown to the model when a step is closed early: how many, and how long each.
_SEEN = 4
_KEEP = 2000
_PLAN = OutputSchema(list[str])

_PLAN_PROMPT = """任务：{task}
{tools}
请把完成这个任务需要做的事拆成按顺序执行的步骤，最多 {limit} 步，每步一句话，说清要做什么。简单的任务只需要一步。
只输出一个 JSON 字符串数组，例如 ["第一步", "第二步"]，不要输出其他内容。"""
_STEP_PROMPT = """总任务：{task}

已完成的步骤：
{done}

当前步骤：{step}

只完成当前步骤，并给出这一步的结果。"""
_STEP_CALLS = "\n这一步最多调用 {calls} 次工具，拿到够用的信息就给出结果。"
_STEP_NO_CALLS = "\n这一步不能调用工具，请直接根据已有信息给出结果。"
_WRAP_PROMPT = """总任务：{task}

已完成的步骤：
{done}

当前步骤：{step}

这一步的步数已经用完，不能再调用工具。这一步已经拿到的工具结果：
{notes}

请根据这些结果写出这一步的结果；没有完成的部分直接说明。"""
_CHECK_PROMPT = """任务：{task}

已执行的步骤和结果：
{done}

判断这些结果是否已经足够回答任务。只输出一个 JSON 对象：
足够时输出 {{"done": true, "plan": []}}；
不够时输出 {{"done": false, "plan": ["还需要做的步骤"]}}，最多 {limit} 步。"""
_ANSWER_PROMPT = """任务：{task}

各步骤的结果：
{done}

请根据以上结果写出给用户的最终回答，使用与任务相同的语言，不要提及步骤本身。"""
_ANSWER_GAPS = "\n有步骤没有完成或没有执行，请在回答里说明缺少哪些信息。"
_SKIPPED = "\n\n因步数不足没有执行的步骤：\n{steps}"
_CUT = "（步数用尽，结果可能不完整）"


class _Check(BaseModel):
    done: bool
    plan: list[str] = []


_CHECK = OutputSchema(_Check)


def _done(run: dict[str, Any]) -> str:
    lines = [
        f"{index}. {step}\n   结果：{result[:_CARRY]}"
        for index, (step, result) in enumerate(run["done"], 1)
    ]
    return "\n".join(lines) or "（无）"


def _steps(value: list[str], limit: int) -> list[str]:
    return [step.strip() for step in value if step.strip()][:limit]


def _left(state: RunState, ctx: StepContext) -> int | None:
    """Return how many actions the run may still take, or None when it has no limit."""
    return None if ctx.max_steps is None else ctx.max_steps - state.turn


def _room(left: int | None) -> int:
    """Return how many plan steps fit into the remaining actions, at least one."""
    if left is None:
        return _MAX_STEPS
    return max(1, min(_MAX_STEPS, (left - _RESERVE) // _PER_STEP))


class PlanExecute:
    """Plan with one model, execute each step with tools, then synthesize the answer.

    ``planner`` writes the plan, checks the results and writes the final answer;
    ``executor`` runs the steps and becomes the run's primary model. Each accepts a
    model spec, an alias, a Model or a ModelClient, and defaults to the Agent's model.

    The Agent's ``max_steps`` is shared out between the plan's steps. A step that uses up
    its share is closed with what its tools returned, and steps that no longer fit are
    skipped, so the run ends with an answer instead of ``MaxStepsError``; each case is
    reported as a recoverable ``error`` event.

    Example:
        gole.Agent(tools=["calculator"], paradigm=gole.paradigms.PlanExecute(planner="smart"))
    """

    def __init__(
        self, planner: ModelRef = None, executor: ModelRef = None, max_replans: int = 2
    ) -> None:
        if max_replans < 0:
            raise ConfigError("Choose max_replans of zero or more.")
        self._planner = client_of(model_source(planner))
        self.primary_model = model_source(executor)
        self.max_replans = max_replans
        self._agent_model: ModelClient | None = None
        self._auto = Auto()

    def bind(self, model: ModelClient) -> None:
        """Use the Agent's model wherever no specific model was given."""
        self._agent_model = model

    def _ask(self, messages: list[Message], schema: OutputSchema) -> CallModel:
        return CallModel(
            messages=messages,
            use_tools=False,
            visible=False,
            model=self._planner or self._agent_model,
            response_schema=schema.schema,
        )

    async def _start(
        self, state: RunState, ctx: StepContext, run: dict[str, Any], plan: list[str]
    ) -> Action:
        """Adopt a plan and begin its first step."""
        state.scratch["plan"] = plan
        state.scratch["thought"] = numbered(plan)
        run["index"] = 0
        return await self._run_step(state, ctx, run)

    async def _run_step(self, state: RunState, ctx: StepContext, run: dict[str, Any]) -> Action:
        """Begin the current plan step with its share of the remaining actions."""
        plan: list[str] = state.scratch["plan"]
        index: int = run["index"]
        left = _left(state, ctx)
        budget = None if left is None else (left - _RESERVE) // (len(plan) - index)
        if budget is not None and budget < 1:
            # Nothing is left for these steps; answer with what the earlier ones found.
            run["skipped"] = plan[index:]
            await ctx.report_error(
                MaxStepsError(
                    f"The action limit ({ctx.max_steps}) left no room for the last "
                    f"{len(plan) - index} plan step(s); answering without them. "
                    "Increase max_steps to run the whole plan."
                )
            )
            return self._answer(state, run)
        run.update(phase="execute", budget=budget, used=0, start=len(state.history))
        request = _STEP_PROMPT.format(task=state.input, done=_done(run), step=plan[index])
        if budget is not None and ctx.tools:
            calls = (budget - 1) // 2
            request += _STEP_CALLS.format(calls=calls) if calls else _STEP_NO_CALLS
        restart(state, [*leading_system(state.messages), Message(role="user", content=request)])
        return await self._execute(state, ctx, run)

    async def _execute(self, state: RunState, ctx: StepContext, run: dict[str, Any]) -> Action:
        """Continue the tool loop of the current step, closing it when its share is used up."""
        action = await self._auto.step(state, ctx)
        if isinstance(action, Finish):
            return await self._close(state, ctx, run, action.output)
        budget: int | None = run["budget"]
        if budget is not None and run["used"] >= budget - 1:
            return self._wrap_up(state, run)
        run["used"] += 1
        return hidden(action)

    def _wrap_up(self, state: RunState, run: dict[str, Any]) -> CallModel:
        """Spend the step's last action on a result written from what its tools returned."""
        run["phase"] = "wrapup"
        seen = [result.output for step in state.history[run["start"] :] for result in step.results]
        notes = "\n\n".join(
            f"[{index}] {text[:_KEEP]}" for index, text in enumerate(seen[-_SEEN:], 1)
        )
        request = _WRAP_PROMPT.format(
            task=state.input,
            done=_done(run),
            step=state.scratch["plan"][run["index"]],
            notes=notes or "（无）",
        )
        # A fresh conversation keeps a prompt-mode tool protocol out of this call.
        return CallModel(
            messages=[*leading_system(run["base"]), Message(role="user", content=request)],
            use_tools=False,
            visible=False,
        )

    async def _close(
        self, state: RunState, ctx: StepContext, run: dict[str, Any], result: str, cut: bool = False
    ) -> Action:
        """Record the current step's result and move on to the next step, the check or the answer."""
        plan: list[str] = state.scratch["plan"]
        if cut:
            run["cut"] = True
            await ctx.report_error(
                MaxStepsError(
                    f"Plan step {len(run['done']) + 1} used its share of {run['budget']} "
                    "action(s) and was closed with what it had found. "
                    "Increase max_steps to give each step more room."
                )
            )
            result = _CUT + result
        run["done"].append((plan[run["index"]], result))
        run["index"] += 1
        if run["index"] < len(plan):
            return await self._run_step(state, ctx, run)
        left = _left(state, ctx)
        # A check is only worth its action when a new step could still run after it.
        if run["replans"] < self.max_replans and (left is None or left >= _RESERVE + 2):
            run["phase"] = "check"
            run["limit"] = _room(None if left is None else left - 1)
            request = _CHECK_PROMPT.format(task=state.input, done=_done(run), limit=run["limit"])
            return self._ask(with_request(run["base"], request), _CHECK)
        return self._answer(state, run)

    async def step(self, state: RunState, ctx: StepContext) -> Action:
        run: dict[str, Any] | None = state.scratch.get("_plan")
        if run is None:
            base = [message.model_copy(deep=True) for message in state.messages]
            tools = "".join(
                f"\n- {tool.spec.name}：{tool.spec.description}" for tool in ctx.tools.values()
            )
            left = _left(state, ctx)
            # The plan call itself and a later check each take one action.
            limit = _room(None if left is None else left - 2)
            request = _PLAN_PROMPT.format(
                task=state.input, tools=f"\n可用工具：{tools}\n" if tools else "", limit=limit
            )
            run = state.scratch["_plan"] = {
                "phase": "plan",
                "base": base,
                "ask": with_request(base, request),
                "retried": False,
                "done": [],
                "replans": 0,
                "index": 0,
                "limit": limit,
            }
            return self._ask(run["ask"], _PLAN)
        reply = (state.last_response.content or "") if state.last_response else ""

        if run["phase"] == "plan":
            try:
                plan = _steps(_PLAN.validate(reply), run["limit"])
                if not plan:
                    raise ValueError("The plan has no steps")
            except (ValueError, SyntaxError, TypeError) as exc:
                if not run["retried"]:
                    run["retried"] = True
                    retry = [
                        *run["ask"],
                        Message(role="assistant", content=reply),
                        Message(
                            role="user",
                            content=f"无法解析这个计划：{exc}。只输出一个 JSON 字符串数组。",
                        ),
                    ]
                    return self._ask(retry, _PLAN)
                await ctx.report_error(exc)
                plan = [state.input]
            return await self._start(state, ctx, run, plan)

        if run["phase"] == "check":
            try:
                verdict = _CHECK.validate(reply)
                plan = [] if verdict.done else _steps(verdict.plan, run["limit"])
            except (ValueError, SyntaxError, TypeError):
                plan = []
            if plan:
                run["replans"] += 1
                return await self._start(state, ctx, run, plan)
            return self._answer(state, run)

        if run["phase"] == "answer":
            return Finish(output=reply)

        if run["phase"] == "wrapup":
            return await self._close(state, ctx, run, reply, cut=True)

        return await self._execute(state, ctx, run)

    def _answer(self, state: RunState, run: dict[str, Any]) -> CallModel:
        run["phase"] = "answer"
        request = _ANSWER_PROMPT.format(task=state.input, done=_done(run))
        skipped: list[str] = run.get("skipped", [])
        if skipped:
            request += _SKIPPED.format(steps=numbered(skipped))
        if skipped or run.get("cut"):
            request += _ANSWER_GAPS
        # The answer continues the working conversation so output corrections can follow it.
        restart(state, with_request(run["base"], request))
        return CallModel(use_tools=False, model=self._planner or self._agent_model)
