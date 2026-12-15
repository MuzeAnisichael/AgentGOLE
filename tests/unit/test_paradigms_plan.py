"""Plan-and-execute runs driven by scripted planner and executor models."""

import golekit as gole
from golekit.paradigms import Direct, PlanExecute
from golekit.testing import FakeModel, fake_tool_call


@gole.tool
def weather(city: str) -> str:
    """Look up a city's weather."""
    return f"{city} 18°C"


def last_user(request) -> str:
    return request["messages"][-1].content or ""


async def test_two_steps_with_a_tool_then_streamed_synthesis():
    planner = FakeModel(['["查巴黎天气", "给出穿衣建议"]', "巴黎 18°C，带件外套。"], name="planner")
    executor = FakeModel(
        [fake_tool_call("weather", {"city": "巴黎"}), "巴黎 18°C", "建议带外套"], name="executor"
    )
    agent = gole.Agent(
        executor,
        instructions="简短回答。",
        tools=[weather],
        paradigm=PlanExecute(planner=planner, max_replans=0),
    )
    events = [event async for event in agent.astream("去巴黎穿什么？")]
    result = events[-1].result
    assert result.text == "巴黎 18°C，带件外套。"
    assert "".join(e.text for e in events if e.type == "token") == result.text
    # Each model only receives its own calls; without replans there is no check call.
    assert len(planner.requests) == 2 and len(executor.requests) == 3
    assert all(request["tools"] is None for request in planner.requests)
    first, _, second = executor.requests
    assert [m.role for m in first["messages"]] == ["system", "user"]
    assert "当前步骤：查巴黎天气" in last_user(first) and "（无）" in last_user(first)
    assert "结果：巴黎 18°C" in last_user(second) and "当前步骤：给出穿衣建议" in last_user(second)
    assert "建议带外套" in last_user(planner.requests[1])
    thoughts = [e.thought for e in events if e.type == "step"]
    assert thoughts[0] == "1. 查巴黎天气\n2. 给出穿衣建议" and not any(thoughts[1:])


async def test_check_replans_once_and_keeps_earlier_results():
    planner = FakeModel(['["a"]', '{"done": false, "plan": ["b"]}', "answer"])
    executor = FakeModel(["result a", "result b"])
    agent = gole.Agent(executor, paradigm=PlanExecute(planner=planner, max_replans=1))
    result = await agent.arun("task")
    assert result.text == "answer"
    # The replan budget is spent, so the second batch is not checked again.
    assert len(planner.requests) == 3 and len(executor.requests) == 2
    assert "result a" in last_user(executor.requests[1])
    assert "result a" in last_user(planner.requests[2])
    assert "result b" in last_user(planner.requests[2])
    thoughts = [e.thought for e in result.trace.events if e.type == "step" and e.thought]
    assert thoughts == ["1. a", "1. b"]
    assert result.usage.total_tokens == 0 and len(result.steps) == 6


async def test_finished_check_goes_straight_to_the_answer():
    planner = FakeModel(['["a"]', "not json", "answer"])
    executor = FakeModel(["result a"])
    agent = gole.Agent(executor, paradigm=PlanExecute(planner=planner))
    assert (await agent.arun("task")).text == "answer"
    assert len(planner.requests) == 3 and len(executor.requests) == 1


async def test_unparseable_plan_is_retried_then_runs_as_one_step():
    planner = FakeModel(["I would first look around.", "Step one, step two.", "answer"])
    executor = FakeModel(["done"])
    agent = gole.Agent(executor, paradigm=PlanExecute(planner=planner, max_replans=0))
    result = await agent.arun("find the cause")
    assert result.text == "answer"
    retry = planner.requests[1]["messages"]
    assert retry[-2].content == "I would first look around." and "无法解析" in (
        retry[-1].content or ""
    )
    errors = [e for e in result.trace.events if e.type == "error"]
    assert len(errors) == 1 and errors[0].recoverable
    assert "当前步骤：find the cause" in last_user(executor.requests[0])


async def test_direct_makes_one_call_without_tools():
    model = FakeModel(["42"])
    result = await gole.Agent(model, paradigm=Direct()).arun("answer", output=int)
    assert result.output == 42 and len(model.requests) == 1
    assert model.requests[0]["tools"] is None
    assert [step.action for step in result.steps] == ["model", "finish"]


async def test_step_that_uses_up_its_share_is_closed_and_the_run_still_answers():
    planner = FakeModel(['["a", "b"]', '{"done": true, "plan": []}', "answer"], name="planner")
    again = [fake_tool_call("weather", {"city": "巴黎"}) for _ in range(4)]
    executor = FakeModel([*again, "partial a", "b done"], name="executor")
    agent = gole.Agent(
        executor, tools=[weather], paradigm=PlanExecute(planner=planner), max_steps=20
    )
    result = await agent.arun("task")
    assert result.text == "answer" and len(result.steps) <= 20
    # Step a had 8 of the remaining actions: seven in its tool loop, the last to write it up.
    assert "最多调用 3 次工具" in last_user(executor.requests[0])
    closing = executor.requests[4]
    assert closing["tools"] is None and "步数已经用完" in last_user(closing)
    assert "巴黎 18°C" in last_user(closing)
    assert "（步数用尽，结果可能不完整）partial a" in last_user(executor.requests[5])
    assert "说明缺少哪些信息" in last_user(planner.requests[2])
    errors = [e for e in result.trace.events if e.type == "error"]
    assert len(errors) == 1 and errors[0].recoverable
    assert "Plan step 1" in str(errors[0].exception)


async def test_plan_is_sized_to_the_action_limit():
    planner = FakeModel(['["a", "b", "c", "d", "e", "f"]', "answer"], name="planner")
    executor = FakeModel(["ra", "rb", "rc"], name="executor")
    agent = gole.Agent(executor, paradigm=PlanExecute(planner=planner, max_replans=0))
    result = await agent.arun("task")
    assert "最多 3 步" in last_user(planner.requests[0])
    assert result.text == "answer" and len(executor.requests) == 3
    assert "rc" in last_user(planner.requests[1]) and "不能调用工具" not in last_user(
        executor.requests[0]
    )


async def test_steps_without_any_actions_left_are_skipped_and_named_in_the_answer():
    planner = FakeModel(['["a"]', "answer"], name="planner")
    executor = FakeModel([], name="executor")
    agent = gole.Agent(executor, paradigm=PlanExecute(planner=planner), max_steps=3)
    result = await agent.arun("task")
    assert result.text == "answer" and not executor.requests
    assert "因步数不足没有执行的步骤：\n1. a" in last_user(planner.requests[1])
    errors = [e for e in result.trace.events if e.type == "error"]
    assert len(errors) == 1 and errors[0].recoverable
