"""
GPU Max Mode - Writer Agent.
Comprehensive Scientific Paper and Report Generator on Dual T4 GPUs.
"""

from __future__ import annotations

from typing import Any
from core.base_agent import BaseAgent
from core.state import AgentState
from agents.agent5_writer.node import compile_academic_report_payload


class GPUMaxWriterAgent(BaseAgent):
    """Writer Agent for GPU Max: Comprehensive scholarly paper builder."""

    def __init__(self, max_internal_retry: int = 2):
        super().__init__(name="GPUMaxWriterAgent", max_internal_retry=max_internal_retry)

    def run(self, state: AgentState) -> dict[str, Any]:
        query = state.get("query") or state.get("question", "")
        self.logger.info(f"[GPU Max Writer] Synthesizing full paper for: '{query}'")

        final_report, report_data = compile_academic_report_payload(state)
        trace = self.log_action("gpu_max_report_written", {"length": len(final_report)})

        return {
            "final_report": final_report,
            "written_report_data": report_data,
            "reasoning_trace": [trace],
        }


