import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from env.sandbox import run_code  # noqa: E402


def test_runs_and_captures_output():
    r = run_code("print('hi')")
    assert r.stdout.strip() == "hi" and r.exit_code == 0 and not r.timed_out


def test_timeout_kills_process():
    r = run_code("while True: pass", timeout_s=1)
    assert r.timed_out


def test_timeout_kills_child_processes_too():
    code = "import subprocess, sys\nsubprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\nwhile True: pass"
    r = run_code(code, timeout_s=1)
    assert r.timed_out


def test_environment_is_scrubbed():
    os.environ["RLVR_SECRET_TEST"] = "leak"
    os.environ["HTTPS_PROXY"] = "http://proxy.invalid"
    r = run_code("import os; print(sorted(os.environ))")
    assert "RLVR_SECRET_TEST" not in r.stdout and "HTTPS_PROXY" not in r.stdout and "HOME" not in r.stdout


def test_runs_in_fresh_temp_dir():
    r = run_code("import os; print(os.listdir('.'))")
    assert r.stdout.strip() == "['main.py']"


def test_large_file_writes_are_capped():
    r = run_code("open('big', 'w').write('x' * 5_000_000)")
    assert r.exit_code != 0


def test_crash_reports_nonzero_exit():
    r = run_code("raise ValueError('boom')")
    assert r.exit_code != 0 and "ValueError" in r.stderr
