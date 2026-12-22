"""The queue logs/queue_loopvec_08b.sh in a TEMP root with a stub python, memguard and pgrep (no model, no GPU): bash
syntax; preflight (files, data, step names, comma-only multi-value settings, --chunk refused in ARGS); every step once
in order, marked done, skipped on a rerun; GPU steps through memguard --max-gb 9.2 --solo, CPU steps (plan report) not;
rc 75 (a yield) resumed; a failing step is a loud LOOPVEC_FAIL + failed marker that stops the queue (per-step
stop-on-fail), LOOPVEC_RETRY_FAILED=1 retries; the stop point after plan / gpu_check / smoke EXITS and only the
stage-owned release file starts the main steps; the wait blocks on a busy model process / another queue shell /
gpu_hold and ignores the queue's own ancestors; settings are in the run key, the chunk knob is not."""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402

Q = os.path.join(_paths.TREE, "logs", "queue_loopvec_08b.sh")
FILES = ("scripts/loopvec_08b/loopvec.py", "scripts/loopvec_08b/lv_core.py", "scripts/loopvec_08b/lv_mlx.py",
         "scripts/loopvec_08b/splits.json", "scripts/m08_32k/m32.py", "scripts/m08_32k/m32_core.py",
         "scripts/math500_08b/m08.py", "scripts/math500_08b/m08_core.py", "scripts/dart_budget/dart_budget.py",
         "scripts/dart_budget/db_core.py", "scripts/loopfix_08b/loopfix.py", "scripts/loopfix_08b/lf_plan.py",
         "scripts/think/loop_gate.py", "scripts/think/tasks.py", "scripts/decode_speed/ds_paged_q35_r3.py",
         "data/think/math/train.jsonl", "data/think/math500/test.jsonl", "scripts/sand_math500/ids_seed0.json")
STUB_PY = r"""#!/bin/bash
s=""; prev=""; for x in "$@"; do [ "$prev" = "--step" ] && s=$x; prev=$x; done
echo "$s $*" >> "$STUB_DIR/calls"
[ "$s" = key ] && { echo "LOOPVEC_KEY abc def ghi jkl"; exit 0; }
if [ -f "$STUB_DIR/yield_$s" ]; then rm -f "$STUB_DIR/yield_$s"; echo "LOOPFIX_YIELDED at x: logs/gpu_hold"; exit 75; fi
if [ -f "$STUB_DIR/fail_$s" ]; then echo "LOOPVEC_FAIL stub failure of $s"; exit 1; fi
echo "LOOPVEC_PASS test/$s rows 1"; exit 0
"""
STUB_MG = r"""#!/bin/bash
echo "MGARGS $*" >> "$STUB_DIR/mgargs"
while [ "$1" != "--" ]; do shift; done; shift
echo "MG $*" >> "$STUB_DIR/mg"
"$@"
"""
STUB_PGREP = r"""#!/bin/bash
case "$2" in *ython*) [ -f "$STUB_DIR/busy_pid" ] && echo "$(cat "$STUB_DIR/busy_pid") python scripts/other.py" ;; esac
case "$2" in *queue_*) if [ -f "$STUB_DIR/peer_pid" ]; then p=$(cat "$STUB_DIR/peer_pid")
  st=$(ps -o stat= -p "$p" 2>/dev/null); case "$st" in ""|Z*) ;; *) echo "$p bash logs/queue_peer.sh" ;; esac; fi
  [ -f "$STUB_DIR/self_pid" ] && echo "$(cat "$STUB_DIR/self_pid") bash logs/queue_loopvec_08b.sh" ;; esac
exit 0
"""
ALL = "plan gpu_check smoke fit_sample fit_vec val_grid test report"


@unittest.skipUnless(os.path.exists(Q), "research scaffolding: tests a research queue shell script "
                     "(logs/queue_*.sh, not shipped)")
class Queue(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="lv_q_")
        self.stub = os.path.join(self.root, "_stub")
        os.makedirs(os.path.join(self.root, "logs"))
        os.makedirs(self.stub)
        for f in FILES:
            p = os.path.join(self.root, f)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as fh:
                fh.write("x\n")
        for nm, body in (("py", STUB_PY), ("mg.sh", STUB_MG), ("pgrep", STUB_PGREP)):
            p = os.path.join(self.stub, nm)
            with open(p, "w") as fh:
                fh.write(body)
            os.chmod(p, 0o755)
        shutil.copy(os.path.join(self.stub, "mg.sh"), os.path.join(self.root, "logs", "memguard.sh"))

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def q(self, steps=ALL, **env):
        e = dict(os.environ, LOOPVEC_ROOT=self.root, LOOPVEC_PY=os.path.join(self.stub, "py"), STUB_DIR=self.stub,
                 LOOPVEC_STEPS=steps, LOOPVEC_NO_WAIT="1", LOOPVEC_PGREP=os.path.join(self.stub, "pgrep"),
                 LOOPVEC_WAIT_SLEEP="0", LOOPVEC_HOLD_AFTER_CHECKS="0")
        if steps is None:
            e.pop("LOOPVEC_STEPS")
        e.update(env)
        return subprocess.run(["bash", Q], capture_output=True, text=True, env=e, timeout=120)

    def calls(self, full=False):
        p = os.path.join(self.stub, "calls")
        if not os.path.exists(p):
            return []
        with open(p) as f:
            return [l.strip() if full else l.split()[0] for l in f]

    def test_syntax(self):
        self.assertEqual(subprocess.run(["bash", "-n", Q]).returncode, 0)

    def test_runs_marks_resumes(self):
        r = self.q(None)
        self.assertEqual(r.returncode, 0, r.stdout[-500:])
        self.assertIn("LOOPVEC_MAIN_END rc=0", r.stdout)
        self.assertEqual([c for c in self.calls() if c != "key"], ALL.split())
        with open(os.path.join(self.stub, "mg")) as f:
            mg = f.read()
        for s in ("gpu_check", "smoke", "fit_sample", "fit_vec", "val_grid", "test"):
            self.assertIn(f"--step {s}", mg)
        for s in ("plan", "report"):
            self.assertNotIn(f"--step {s}", mg)
        with open(os.path.join(self.stub, "mgargs")) as f:
            mga = f.read()
        self.assertIn("--max-gb 9.2", mga)
        self.assertIn("--solo", mga)
        self.assertIn("--fit-layers 11,13,15,17,19,21 --grid-layers 15,19 --modes gproj,gsub --strengths 0.1 --k 4 "
                      "--k-topup 8 --topup-below 40", mg)
        self.assertNotIn("--extra-proj", mg)
        self.assertIn("--m32-out-root outputs/m08_32k", mg)
        r2 = self.q(None)
        self.assertEqual(r2.returncode, 0)
        self.assertEqual([c for c in self.calls() if c != "key"], ALL.split())

    def test_yield_then_resume(self):
        open(os.path.join(self.stub, "yield_val_grid"), "w").close()
        r = self.q("val_grid report")
        self.assertEqual(r.returncode, 0, r.stdout[-500:])
        self.assertIn("LOOPVEC_YIELDED val_grid", r.stdout)
        self.assertIn("LOOPVEC_STEP_RESUME val_grid", r.stdout)
        self.assertEqual([c for c in self.calls() if c != "key"], ["val_grid", "val_grid", "report"])

    def test_failure_is_loud_and_stops(self):
        open(os.path.join(self.stub, "fail_gpu_check"), "w").close()
        r = self.q("plan gpu_check smoke")
        self.assertEqual(r.returncode, 1)
        self.assertIn("LOOPVEC_FAIL gpu_check rc=1", r.stdout)
        self.assertIn("LOOPVEC_FAIL stub failure of gpu_check", r.stdout)
        self.assertNotIn("smoke", self.calls())
        r2 = self.q("plan gpu_check smoke")
        self.assertIn("failed earlier", r2.stdout)
        os.remove(os.path.join(self.stub, "fail_gpu_check"))
        r3 = self.q("plan gpu_check smoke", LOOPVEC_RETRY_FAILED="1")
        self.assertEqual(r3.returncode, 0, r3.stdout[-400:])

    def test_preflight(self):
        r = self.q("plan bogus")
        self.assertEqual(r.returncode, 1)
        self.assertIn("LOOPVEC_FAIL preflight: unknown step bogus", r.stdout)
        for env, msg in ((dict(LOOPVEC_STRENGTHS="0.1 0.2"), "LOOPVEC_STRENGTHS"),
                         (dict(LOOPVEC_GRID_LAYERS="15 19"), "GRID_LAYERS"),
                         (dict(LOOPVEC_MODES="proj,bogus"), "LOOPVEC_MODES"),
                         (dict(LOOPVEC_CHUNK="x"), "LOOPVEC_CHUNK=x"),
                         (dict(LOOPVEC_ARGS="--chunk 4"), "LOOPVEC_ARGS carries --chunk"),
                         (dict(LOOPVEC_K="4,8"), "LOOPVEC_K=4,8"), (dict(LOOPVEC_EXTRA_PROJ="yes"), "LOOPVEC_EXTRA_PROJ")):
            r = self.q("plan", **env)
            self.assertEqual(r.returncode, 1, env)
            self.assertIn(msg, r.stdout)
        self.assertEqual([c for c in self.calls() if c != "key"], [])
        os.remove(os.path.join(self.root, "data/think/math/train.jsonl"))
        r = self.q("plan")
        self.assertIn("data/think/math/train.jsonl missing", r.stdout)
        self.assertEqual(subprocess.run(["bash", Q, "x"], capture_output=True, text=True).returncode, 2)

    def test_stop_point_and_release(self):
        r = self.q(ALL, LOOPVEC_HOLD_AFTER_CHECKS="1")
        self.assertEqual(r.returncode, 0)
        self.assertIn("LOOPVEC_AWAIT_USER", r.stdout)
        self.assertEqual([c for c in self.calls() if c != "key"], ["plan", "gpu_check", "smoke"])
        rel = re.search(r"touch (logs/loopvec_release\.\d+)", r.stdout).group(1)
        open(os.path.join(self.root, rel), "w").close()
        r2 = self.q(ALL, LOOPVEC_HOLD_AFTER_CHECKS="1")
        self.assertEqual(r2.returncode, 0, r2.stdout[-400:])
        self.assertIn("LOOPVEC_RELEASED", r2.stdout)
        self.assertEqual([c for c in self.calls() if c != "key"], ALL.split())

    def test_wait_busy_queue_hold_and_ancestors(self):
        open(os.path.join(self.stub, "busy_pid"), "w").write("99999")
        r = self.q("plan", LOOPVEC_NO_WAIT="0", LOOPVEC_WAIT_MAX="1")
        self.assertEqual(r.returncode, 1)
        self.assertIn("LOOPVEC_WAIT_FAIL key still blocked: busy", r.stdout)    # audit N5: the key step waits too
        self.assertEqual(self.calls(), [])
        os.remove(os.path.join(self.stub, "busy_pid"))
        peer = subprocess.Popen(["sleep", "30"])
        try:
            open(os.path.join(self.stub, "peer_pid"), "w").write(str(peer.pid))
            r = self.q("plan", LOOPVEC_NO_WAIT="0", LOOPVEC_WAIT_MAX="1")
            self.assertIn("LOOPVEC_WAIT_FAIL key still blocked: busy", r.stdout)
            self.assertIn("queue_peer.sh", r.stdout)
        finally:
            peer.kill()
            peer.wait()
        os.remove(os.path.join(self.stub, "peer_pid"))
        open(os.path.join(self.stub, "self_pid"), "w").write(str(os.getpid()))   # an ANCESTOR of the queue: ignored
        r = self.q("plan", LOOPVEC_NO_WAIT="0", LOOPVEC_WAIT_MAX="1")
        self.assertEqual(r.returncode, 0, r.stdout[-300:])
        os.makedirs(os.path.join(self.root, "logs"), exist_ok=True)
        open(os.path.join(self.root, "logs", "gpu_hold"), "w").close()
        r = self.q("report", LOOPVEC_NO_WAIT="0", LOOPVEC_WAIT_MAX="1")
        self.assertIn("hold file logs/gpu_hold", r.stdout)

    def test_runkey_settings_not_speedups(self):
        self.q("plan")
        self.q("plan", LOOPVEC_CHUNK="7")
        mk = os.path.join(self.root, "outputs/loopvec_08b/queue_state")
        self.assertEqual(len([f for f in os.listdir(mk) if f.startswith("plan.")]), 1)       # same key: skipped
        full = [c for c in self.calls(full=True) if c.startswith("plan")]
        self.assertEqual(len(full), 1)
        self.q("plan", LOOPVEC_STRENGTHS="0.05,0.1")
        self.assertEqual(len([f for f in os.listdir(mk) if f.startswith("plan.")]), 2)       # a SETTING re-keys
        self.q("plan", LOOPVEC_EXTRA_PROJ="1")
        self.assertEqual(len([f for f in os.listdir(mk) if f.startswith("plan.")]), 3)
        self.assertIn("--extra-proj", [c for c in self.calls(full=True) if c.startswith("plan")][-1])
        self.q("gpu_check", LOOPVEC_CHUNK="7")
        self.assertIn("--chunk 7", [c for c in self.calls(full=True) if c.startswith("gpu_check")][0])


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
