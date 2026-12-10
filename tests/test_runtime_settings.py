import tempfile
import unittest
from pathlib import Path
from unittest.mock import PropertyMock, patch

from monopoly_nlp.agents.local_runtime import LocalModelRuntime, MODEL_ALIAS, MODEL_ALIAS_32B


def runtime_settings(*, threads=6, startup_timeout_seconds=77):
    return {
        "models": {
            MODEL_ALIAS: {"gpu_layers": 11, "context_size": 1536},
            MODEL_ALIAS_32B: {"gpu_layers": 17, "context_size": 2048},
        },
        "parallel": 3,
        "threads": threads,
        "reasoning": "on",
        "startup_timeout_seconds": startup_timeout_seconds,
    }


class RuntimeSettingsTests(unittest.TestCase):
    def test_selected_model_settings_reach_server_command(self):
        runtime = LocalModelRuntime(MODEL_ALIAS_32B, runtime_settings(), endpoint="http://127.0.0.1:12567/v1")
        with tempfile.TemporaryDirectory() as temp:
            executable = Path(temp) / "bin" / "llama-server.exe"
            with (
                patch("monopoly_nlp.agents.local_runtime.RUNTIME_ROOT", Path(temp)),
                patch.object(LocalModelRuntime, "installed", new_callable=PropertyMock, return_value=True),
                patch.object(LocalModelRuntime, "server_executable", new_callable=PropertyMock, return_value=executable),
                patch.object(runtime, "_healthy", side_effect=[False, True]),
                patch("monopoly_nlp.agents.local_runtime.subprocess.Popen") as popen,
            ):
                try:
                    popen.return_value.poll.return_value = None
                    runtime.ensure_running()
                    args = popen.call_args.args[0]
                    self.assertEqual(args[args.index("--n-gpu-layers") + 1], "17")
                    self.assertEqual(args[args.index("--ctx-size") + 1], "2048")
                    self.assertEqual(args[args.index("--parallel") + 1], "3")
                    self.assertEqual(args[args.index("--reasoning") + 1], "on")
                    self.assertEqual(args[args.index("--threads") + 1], "6")
                    self.assertEqual(args[args.index("--alias") + 1], MODEL_ALIAS_32B)
                    self.assertEqual(args[args.index("--port") + 1], "12567")
                finally:
                    runtime._close_log()

    def test_zero_threads_leaves_thread_count_to_server(self):
        runtime = LocalModelRuntime(MODEL_ALIAS, runtime_settings(threads=0))
        with tempfile.TemporaryDirectory() as temp:
            executable = Path(temp) / "bin" / "llama-server.exe"
            with (
                patch("monopoly_nlp.agents.local_runtime.RUNTIME_ROOT", Path(temp)),
                patch.object(LocalModelRuntime, "installed", new_callable=PropertyMock, return_value=True),
                patch.object(LocalModelRuntime, "server_executable", new_callable=PropertyMock, return_value=executable),
                patch.object(runtime, "_healthy", side_effect=[False, True]),
                patch("monopoly_nlp.agents.local_runtime.subprocess.Popen") as popen,
            ):
                try:
                    popen.return_value.poll.return_value = None
                    runtime.ensure_running()
                    args = popen.call_args.args[0]
                    self.assertNotIn("--threads", args)
                    self.assertEqual(args[args.index("--n-gpu-layers") + 1], "11")
                    self.assertEqual(args[args.index("--ctx-size") + 1], "1536")
                finally:
                    runtime._close_log()

    def test_configured_startup_timeout_is_used(self):
        runtime = LocalModelRuntime(MODEL_ALIAS, runtime_settings(startup_timeout_seconds=77))
        with tempfile.TemporaryDirectory() as temp:
            executable = Path(temp) / "bin" / "llama-server.exe"
            with (
                patch("monopoly_nlp.agents.local_runtime.RUNTIME_ROOT", Path(temp)),
                patch.object(LocalModelRuntime, "installed", new_callable=PropertyMock, return_value=True),
                patch.object(LocalModelRuntime, "server_executable", new_callable=PropertyMock, return_value=executable),
                patch.object(runtime, "_healthy", side_effect=[False, True]) as healthy,
                patch("monopoly_nlp.agents.local_runtime.time.monotonic", side_effect=[10.0, 90.0]),
                patch("monopoly_nlp.agents.local_runtime.subprocess.Popen") as popen,
            ):
                popen.return_value.poll.return_value = None
                with self.assertRaisesRegex(RuntimeError, "nie uruchomił się"):
                    runtime.ensure_running()
                self.assertEqual(healthy.call_count, 1)

    def test_existing_unowned_server_is_rejected(self):
        runtime = LocalModelRuntime(MODEL_ALIAS, runtime_settings())
        with (
            patch.object(LocalModelRuntime, "installed", new_callable=PropertyMock, return_value=True),
            patch.object(runtime, "_healthy", return_value=True),
            patch("monopoly_nlp.agents.local_runtime.subprocess.Popen") as popen,
        ):
            with self.assertRaisesRegex(RuntimeError, "inny serwer"):
                runtime.ensure_running()
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
