defmodule Sagents.AgentServerRequestIdentityTest do
  use Sagents.BaseCase, async: false
  use Mimic

  alias Sagents.{Agent, AgentServer}
  alias LangChain.Chains.LLMChain
  alias LangChain.Message

  setup :verify_on_exit!

  setup_all do
    Mimic.copy(Agent)
    :ok
  end

  setup do
    test_pid = self()

    stub(Agent, :execute, fn _agent, state, opts ->
      send(test_pid, {:executing, self(), state, opts})

      receive do
        :finish -> {:ok, state}
      end
    end)

    agent = create_test_agent()

    pid =
      start_supervised!(
        {AgentServer, agent: agent, name: AgentServer.get_name(agent.agent_id), pubsub: nil}
      )

    Mimic.allow(Agent, self(), pid)
    {:ok, ^pid, _ref} = AgentServer.subscribe_request_events(agent.agent_id)
    %{agent: agent, pid: pid}
  end

  test "cancels the accepted request before its normal completion", %{agent: agent, pid: pid} do
    assert {:ok, {^pid, 1} = request} =
             AgentServer.submit_request(agent.agent_id, Message.new_user!("first"))

    assert_receive {:executing, run, _state, _opts}
    ref = Process.monitor(run)
    assert :ok = AgentServer.cancel_request(request)
    assert_receive {:DOWN, ^ref, :process, ^run, _reason}
    assert_receive {:agent_request, ^request, {:status_changed, :cancelled, nil}}
    assert AgentServer.get_status(agent.agent_id) == :cancelled
    assert {:error, :not_active} = AgentServer.cancel_request(request)
  end

  test "queued identity is not the active request and survives handoff", %{agent: agent, pid: pid} do
    assert {:ok, {^pid, 1} = first} =
             AgentServer.submit_request(agent.agent_id, Message.new_user!("first"))

    assert_receive {:executing, run, _state, _opts}

    assert {:ok, {^pid, 2} = queued} =
             AgentServer.submit_request(agent.agent_id, Message.new_user!("second"))

    assert {:error, :not_active} = AgentServer.cancel_request(queued)
    assert AgentServer.get_status(agent.agent_id) == :running

    send(run, :finish)
    assert_receive {:executing, next_run, state, _opts}
    assert state.user_request_seq == 2
    assert {:error, :not_active} = AgentServer.cancel_request(first)
    assert AgentServer.get_status(agent.agent_id) == :running
    assert :ok = AgentServer.cancel_request(queued)
    assert_receive {:agent_request, ^queued, {:status_changed, :cancelled, nil}}
    ref = Process.monitor(next_run)
    assert_receive {:DOWN, ^ref, :process, ^next_run, _reason}
  end

  test "merged queued human messages share their future request identity", %{agent: agent} do
    {:ok, first} = AgentServer.submit_request(agent.agent_id, Message.new_user!("first"))
    assert_receive {:executing, _run, _state, _opts}
    {:ok, queued} = AgentServer.submit_request(agent.agent_id, Message.new_user!("second"))
    assert {:ok, ^queued} = AgentServer.submit_request(agent.agent_id, Message.new_user!("more"))
    refute queued == first
    assert :ok = AgentServer.cancel_request(first)
  end

  test "an old server identity cannot cancel its replacement", %{agent: agent, pid: pid} do
    {:ok, old} = AgentServer.submit_request(agent.agent_id, Message.new_user!("old"))
    assert_receive {:executing, _run, _state, _opts}
    assert :ok = AgentServer.cancel_request(old)
    stop_supervised!(AgentServer)

    replacement =
      start_supervised!(
        {AgentServer, agent: agent, name: AgentServer.get_name(agent.agent_id), pubsub: nil}
      )

    Mimic.allow(Agent, self(), replacement)
    {:ok, current} = AgentServer.submit_request(agent.agent_id, Message.new_user!("new"))
    assert_receive {:executing, _run, _state, _opts}
    assert {^pid, 1} = old
    assert {^replacement, 1} = current
    assert {:error, :not_running} = AgentServer.cancel_request(old)
    assert AgentServer.get_status(agent.agent_id) == :running
    assert :ok = AgentServer.cancel_request(current)
  end

  test "callback events retain the original identity after another request starts", %{
    agent: agent
  } do
    {:ok, first} = AgentServer.submit_request(agent.agent_id, Message.new_user!("first"))
    assert_receive {:executing, _run, _state, opts}
    [callbacks] = opts[:callbacks]
    assert :ok = AgentServer.cancel_request(first)
    {:ok, second} = AgentServer.submit_request(agent.agent_id, Message.new_user!("second"))
    assert_receive {:executing, _run, _state, _opts}

    old_answer = Message.new_assistant!("old answer")
    content = old_answer.content

    callbacks.on_message_processed.(
      %LLMChain{custom_context: %{user_request_seq: 1}},
      old_answer
    )

    assert_receive {:agent_request, ^first, {:llm_message, %Message{content: ^content}}}
    refute_received {:agent_request, ^second, {:llm_message, %Message{content: ^content}}}
    assert :ok = AgentServer.cancel_request(second)
  end

  test "existing untagged and tagged subscriber envelopes remain unchanged", %{agent: agent} do
    parent = self()

    receiver = fn label ->
      fn ->
        receive do
          event -> send(parent, {label, event})
        end
      end
    end

    plain = spawn(receiver.(:plain))
    tagged = spawn(receiver.(:tagged))
    assert {:ok, _pid, _ref} = AgentServer.subscribe(agent.agent_id, [], plain)
    assert {:ok, _pid, _ref} = AgentServer.subscribe(agent.agent_id, [tag: :existing], tagged)
    assert_receive {:plain, {:agent, {:status_changed, :idle, nil}}}
    assert_receive {:tagged, {:agent, :existing, {:status_changed, :idle, nil}}}
  end

  test "exclusive submission cannot join another active or queued request", %{agent: agent} do
    {:ok, first} = AgentServer.submit_request(agent.agent_id, Message.new_user!("first"))
    assert_receive {:executing, _run, _state, _opts}

    assert {:error, :busy} =
             AgentServer.submit_request(agent.agent_id, Message.new_user!("voice"), queue: false)

    {:ok, _queued} = AgentServer.submit_request(agent.agent_id, Message.new_user!("typed"))
    assert :ok = AgentServer.cancel_request(first)

    assert {:error, :busy} =
             AgentServer.submit_request(agent.agent_id, Message.new_user!("voice"), queue: false)

    assert Enum.count(AgentServer.get_state(agent.agent_id).messages) == 1
  end
end
