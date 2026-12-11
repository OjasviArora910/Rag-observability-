"""Agent endpoints on the existing FastAPI application."""
import secrets
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from pydantic import Field

from app.agent.catalogue import Identifier, Schema, Scope, build_catalogue
from app.agent.loop import Agent
from app.agent.provider import NativeProvider, OfflineProvider
from app.agent.runtime import ReportStore, Runtime


class AgentRequest(Schema):
    question: str = Field(min_length=1, max_length=4000)
    session_id: Identifier | None = None
    document_ids: list[Identifier] | None = Field(default=None, max_length=50)
    allow_report: bool = False


def make_agent(state, retriever, provider=None):
    s = state.s
    reports = ReportStore(s.agent_report_dir or s.data_dir / "agent-reports")
    tools = build_catalogue(retriever, state.registry, state.queue, reports, Path("evaluation/results"))
    provider = provider or (OfflineProvider() if s.provider_mode == "fake" else NativeProvider(s))
    return Agent(s, provider, Runtime(tools, s), state.embedder.model_name)


def register_agent_routes(app: FastAPI):
    def get_agent():
        if not app.state.s.agent_enabled:
            raise HTTPException(404, "Agent mode is disabled.")
        return app.state.agent

    @app.get("/api/v1/agent/tools")
    async def agent_tools():
        agent = get_agent()
        return {"tools": [tool.definition() for tool in agent.runtime.tools.values()
                          if not tool.permission]}

    @app.post("/api/v1/agent/run")
    async def run_agent(req: AgentRequest, authorization: str | None = Header(default=None)):
        agent = get_agent()
        configured = app.state.s.agent_report_token
        allowed = bool(configured and authorization and secrets.compare_digest(
            authorization.encode(), ("Bearer " + configured.get_secret_value()).encode()))
        if req.allow_report and not allowed:
            raise HTTPException(403, "Report writes require authorization.")
        question = req.question.strip()
        if not question:
            raise HTTPException(422, "Question is required.")
        ids = frozenset(req.document_ids) if req.document_ids is not None else None
        return await agent.run(question, req.session_id, Scope(ids, req.allow_report and allowed))

