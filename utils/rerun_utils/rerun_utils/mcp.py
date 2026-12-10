from __future__ import annotations

import asyncio

from arena_bringup.viz_backends import env_idx_from_ns

from arena_mcp.core import Domain, ToolError, proc, tg
from rerun_utils import views

domain = Domain(
    "viz",
    """Live web views of an env in the Rerun viewer: viz_rerun_start runs the rerun bridge of an env detached and returns the viewer URL,
    viz_rerun_list shows the views every process (this server, the CLI, the dashboard) started, viz_rerun_stop ends one.""",
    requires=("rerun", "rclpy"),
)

NO_VIEW = "viz_rerun_list shows the live views"


@domain.tool(idempotent=True)
async def viz_rerun_start(
    env_id: int | None = None,
    web_port: int = 0,
    grpc_port: int = 0,
    memory_limit: str = "128MiB",
    max_rate_hz: float = 30.0,
    domain_id: int | None = None,
    ns: str | None = None,
) -> dict[str, object]:
    """Start the Rerun web view of an env and return its viewer URL, or the live view when the env has one (started false). A port of 0 picks a free one, memory_limit is what the gRPC server buffers for viewers that connect later, max_rate_hz caps updates per topic and tf frame (0 = uncapped). The bridge ends itself a minute after its last viewer left (or a minute after the start when none came)."""
    dom = views.resolve_domain_id(domain_id)
    local_dom = views.resolve_domain_id(None)
    if ns is not None:
        resolved_ns = ns
        env = env_idx_from_ns(resolved_ns) if env_id is None else env_id
    elif domain_id is not None and dom != local_dom:
        env = 0 if env_id is None else env_id
        resolved_ns = f"/env_{env}"
    else:
        resolved_ns = await tg(env_id)
        env = env_idx_from_ns(resolved_ns) if env_id is None else env_id

    view = views.load(env, domain_id=dom)
    if view is not None:
        return {**_start_result(view), "started": False}
    try:
        view = await asyncio.to_thread(
            views.spawn,
            env,
            resolved_ns,
            web_port,
            grpc_port,
            [f"memory_limit:={memory_limit}", f"max_rate_hz:={float(max_rate_hz)}"],
            domain_id=dom,
        )
    except views.StartTimeout as e:
        await proc.stop_group(e.pid)
        raise ToolError(str(e), hint="system_logs shows the bridge log, the env must have finished its first reset") from e
    except RuntimeError as e:
        raise ToolError(str(e), hint="is the runtime up? the bridge waits for the env node") from e
    return {**_start_result(view), "started": True}


@domain.tool(destructive=True, idempotent=True)
async def viz_rerun_stop(env_id: int | None = None, domain_id: int | None = None) -> dict[str, object]:
    """Stop the Rerun web view of an env: SIGINT to the bridge's process group, escalating after the grace period."""
    if env_id is None:
        live = views.load_all(domain_id=domain_id)
        if len(live) != 1:
            raise ToolError(f"{len(live)} rerun views are up, pass env_id", hint=NO_VIEW)
        env_id = live[0].env_id
    view = views.load(env_id, domain_id=domain_id)
    if view is None:
        return {"env_id": env_id, "stopped": False}
    await proc.stop_group(view.pid)
    views.forget(env_id, domain_id=domain_id)
    return {"env_id": env_id, "stopped": True}


@domain.tool(read_only=True)
def viz_rerun_list(domain_id: int | None = None) -> dict[str, object]:
    """The live Rerun views of this machine: env, bridge pid, ports and viewer URL."""
    return {"views": [view.public() for view in views.load_all(domain_id=domain_id)]}


def _start_result(view: views.View) -> dict[str, object]:
    public = view.public()
    del public["alive"]
    return public
