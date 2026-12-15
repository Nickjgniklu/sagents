defmodule Sagents.Drain do
  @moduledoc """
  Drains this node's agents before their supervisors terminate them.

  Call `drain/1` from the host's pre-shutdown window, while the registry,
  Repo and PubSub are still alive. Agents keep processing task output and
  normal completion/interrupt callbacks, but stop accepting new work.
  Queued follow-ups remain in the persisted snapshot for the next host.

  The deadline is shared by all local agents. A timeout leaves admission
  closed and lets the host proceed with its existing shutdown fallback.
  This does not protect against abrupt node loss or persistence failures.
  """

  @flag {__MODULE__, :draining?}

  @spec draining?() :: boolean()
  def draining?, do: :persistent_term.get(@flag, false)

  @doc false
  def reset, do: :persistent_term.put(@flag, false)

  @spec drain(non_neg_integer()) :: :ok | {:error, :timeout | :agent_down}
  def drain(timeout) when is_integer(timeout) and timeout >= 0 do
    deadline = System.monotonic_time(:millisecond) + timeout
    :persistent_term.put(@flag, true)

    pids =
      if Sagents.ProcessRegistry.available?() do
        Sagents.ProcessRegistry.select([
          {{{:agent_server, :_}, :"$1", :_}, [{:==, {:node, :"$1"}, node()}], [:"$1"]}
        ])
      else
        []
      end

    pids
    |> Task.async_stream(&await_agent(&1, deadline),
      max_concurrency: max(length(pids), 1),
      timeout: :infinity,
      ordered: false
    )
    |> Enum.reduce(:ok, fn
      {:ok, :ok}, result -> result
      {:ok, {:error, _reason} = error}, _result -> error
    end)
  end

  defp await_agent(pid, deadline) do
    timeout = max(deadline - System.monotonic_time(:millisecond), 0)
    GenServer.call(pid, :drain, timeout)
  catch
    :exit, {:timeout, _call} -> {:error, :timeout}
    :exit, _reason -> {:error, :agent_down}
  end
end
