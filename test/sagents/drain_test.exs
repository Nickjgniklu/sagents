defmodule Sagents.DrainTest do
  use Sagents.BaseCase, async: false
  use Mimic

  alias Sagents.{Agent, AgentServer, Drain, State, TestStoredPersistence}
  alias Sagents.TestDisplayMessagePersistenceForwarding, as: Forwarder

  setup :set_mimic_global
  setup :verify_on_exit!

  setup_all do
    Mimic.copy(Agent)
    :ok
  end

  setup do
    Drain.reset()
    TestStoredPersistence.setup()
    Forwarder.register_test_process(self())
    Forwarder.clear_synthetic_response()
    on_exit(&Drain.reset/0)
    :ok
  end

  for outcome <- [:completed, :interrupted, :error] do
    @tag outcome: outcome
    test "draining processes output and normal #{outcome} finalization without starting queued work",
         %{outcome: outcome} do
      owner = self()

      attrs = %{
        message_type: "assistant",
        content_type: "text",
        content: %{"text" => "Tool result"}
      }

      halt = %{type: :halt, message: "User action required", source_tool: "test"}

      expect(Agent, :execute, fn agent, state, _opts ->
        send(owner, {:executing, self()})

        receive do
          :finish ->
            AgentServer.save_synthetic_message_from(agent.agent_id, attrs)
            state = State.add_message(state, Message.new_assistant!("Finished work"))

            case outcome do
              :completed -> {:ok, state}
              :interrupted -> {:interrupt, %{state | interrupt_data: halt}, halt}
              :error -> {:error, :test_failure}
            end
        after
          2_000 -> {:error, :test_gate_timeout}
        end
      end)

      {agent_id, pid} = start_agent()
      assert {:ok, ^pid, _ref} = AgentServer.subscribe(agent_id)
      assert_receive {:agent, {:status_changed, :idle, nil}}
      assert :ok = AgentServer.execute(agent_id)
      assert_receive {:executing, execution}
      assert_receive {:agent, {:status_changed, :running, nil}}
      assert :ok = AgentServer.add_message(agent_id, Message.new_user!("Follow up"))

      # An asynchronous call lets this process control the tool while the
      # drain caller waits. The following read is a same-sender mailbox barrier.
      request = :gen_server.send_request(pid, :drain)
      AgentServer.get_state(agent_id)

      assert {:error, :draining} =
               AgentServer.add_message(agent_id, Message.new_user!("Too late"))

      assert :timeout = :gen_server.wait_response(request, 0)

      # A callback must still be handled before the active execution finishes.
      AgentServer.save_synthetic_message_from(agent_id, attrs)
      assert_receive {:saved_synthetic_message, _, ^attrs, _}
      assert :timeout = :gen_server.wait_response(request, 0)

      send(execution, :finish)
      assert {:reply, :ok} = :gen_server.wait_response(request, 1_000)
      assert_receive {:saved_synthetic_message, _, ^attrs, _}

      status = %{completed: :idle, interrupted: :interrupted, error: :error}[outcome]
      assert AgentServer.get_status(agent_id) == status
      assert_receive {:agent, {:status_changed, ^status, _}}
      assert {:error, :draining} = AgentServer.execute(agent_id)
      assert {:error, :draining} = AgentServer.resume(agent_id, %{})

      if outcome == :interrupted do
        assert_receive {:saved_synthetic_message, _,
                        %{content: %{"text" => "User action required"}}, _}
      end

      writes = TestStoredPersistence.writes(agent_id)

      lifecycle =
        %{completed: :on_completion, interrupted: :on_interrupt, error: :on_error}[outcome]

      assert Enum.any?(writes, fn {event, _snapshot} -> event == lifecycle end)
      assert {:on_shutdown, snapshot} = List.last(writes)
      assert snapshot["pending_message"] != nil

      # Persisted follow-up survives a fresh process; draining never executes it.
      monitor = Process.monitor(pid)
      stop_supervised!({AgentServer, agent_id})
      assert_receive {:DOWN, ^monitor, :process, ^pid, :shutdown}
      assert_receive {:agent, {:agent_shutdown, %{status: ^status}}}
      assert {:on_shutdown, final_snapshot} = List.last(TestStoredPersistence.writes(agent_id))

      assert Map.take(final_snapshot, ["state", "pending_message"]) ==
               Map.take(snapshot, ["state", "pending_message"])

      Drain.reset()

      if outcome == :completed do
        {^agent_id, _restored} = start_agent(agent_id)

        assert Enum.any?(AgentServer.get_state(agent_id).messages, fn message ->
                 LangChain.Message.ContentPart.content_to_string(message.content) ==
                   "Finished work"
               end)
      end
    end
  end

  test "node drain closes admission and drains idle agents" do
    {agent_id, _pid} = start_agent()

    assert :ok = Drain.drain(1_000)
    assert Drain.draining?()
    assert {:error, :draining} = AgentServer.execute(agent_id)
    assert {:error, :draining} = GenServer.start(AgentServer, agent: create_test_agent())
    assert {:on_shutdown, _snapshot} = List.last(TestStoredPersistence.writes(agent_id))
  end

  test "one deadline bounds multiple active agents and leaves output delivery alive" do
    owner = self()

    expect(Agent, :execute, 2, fn _agent, state, _opts ->
      send(owner, {:executing, self()})

      receive do
        :finish -> {:ok, state}
      after
        2_000 -> {:error, :test_gate_timeout}
      end
    end)

    {first, _pid} = start_agent()
    {second, _pid} = start_agent()
    :ok = AgentServer.execute(first)
    :ok = AgentServer.execute(second)
    assert_receive {:executing, one}
    assert_receive {:executing, two}

    {elapsed_us, result} = :timer.tc(fn -> Drain.drain(250) end)
    assert result == {:error, :timeout}
    # Two independent 250ms waits would exceed this bound.
    assert elapsed_us < 450_000
    assert {:error, :draining} = AgentServer.add_message(first, Message.new_user!("New work"))
    assert {:error, :draining} = AgentServer.add_message(second, Message.new_user!("New work"))

    send(one, :finish)
    send(two, :finish)
    assert :ok = Drain.drain(1_000)
    assert AgentServer.get_status(first) == :idle
    assert AgentServer.get_status(second) == :idle
  end

  defp start_agent(agent_id \\ generate_test_agent_id()) do
    agent = create_test_agent(agent_id: agent_id)

    pid =
      start_supervised!(
        {AgentServer,
         agent: agent,
         initial_state: State.new!(%{messages: [Message.new_user!("Do work")]}),
         conversation_id: agent_id,
         agent_persistence: TestStoredPersistence,
         display_message_persistence: Forwarder},
        id: {AgentServer, agent_id}
      )

    {agent_id, pid}
  end
end
