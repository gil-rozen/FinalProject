from agents.base_agent import BaseAgent
from state import HarnessState
from tools.sandbox import SandboxRunner
# [TRACE] error categorization helper + timer for verification events
from state import classify_error
import time

class ExecutorAgent(BaseAgent):
    def run(self, state: HarnessState):
        self.log(state, "Booting code inside isolated Sandbox subprocess...")
        # [TRACE] time the sandbox run
        sandbox_start = time.perf_counter()
        success, output = SandboxRunner.verify_execution(state.current_code)
        state.execution_success = success
        state.runtime_error = None if success else output

        # [TRACE] structured result of sandbox execution
        state.record_event(
            "verification",
            check="sandbox",
            repair_iteration=state.iteration,
            passed=success,
            duration_sec=round(time.perf_counter() - sandbox_start, 3),
            error_category="none" if success else classify_error(output),
        )

        if success:
            self.log(state, f"Sandbox Verification passed: {output}", "SUCCESS")
        else:
            self.log(state, f"Sandbox Runtime Crash detected:\n{output}", "ERROR")
