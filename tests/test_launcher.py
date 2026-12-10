import contextlib
import io
import tkinter as tk
import unittest
from unittest.mock import patch

import run


class LauncherTests(unittest.TestCase):
    def test_reports_missing_tcl_runtime_clearly(self):
        error = tk.TclError("Can't find a usable init.tcl")
        stderr = io.StringIO()
        with patch.object(run, "launch_gui", side_effect=error):
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as result:
                    run.main()
        self.assertEqual(result.exception.code, 2)
        self.assertIn("nie ma działającego Tcl/Tk", stderr.getvalue())

    def test_other_tk_errors_are_not_hidden(self):
        with patch.object(run, "launch_gui", side_effect=tk.TclError("display failure")):
            with self.assertRaisesRegex(tk.TclError, "display failure"):
                run.main()


if __name__ == "__main__":
    unittest.main()
