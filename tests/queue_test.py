"""
Tests for the job queue, with real solves of a few frames of the sample clip.

  venv\\Scripts\\python.exe tests\\queue_test.py
"""
import json
import os
import signal
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
sys.path.insert(0, ROOT + "/worker")
import ma2_queue  # noqa: E402

CLIP = ROOT + "/MatAnyone2/inputs/video/test-sample1/%05d.jpg"
MASK = ROOT + "/MatAnyone2/inputs/mask/test-sample1.png"
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def make_job(root, name, last=4):
    folder = "%s/%s" % (root, name)
    os.makedirs(folder)
    with open(folder + "/job.json", "w") as f:
        json.dump({"frames": CLIP, "first": 0, "last": last, "out": "matte/matte.%04d.exr",
                   "people": [{"name": "anna", "masks": {"0": MASK}}], "cancel_file": "cancel"}, f)
    return folder


def state(folder):
    return ma2_queue.job_state(folder)[0]


def status(folder):
    return ma2_queue.read_json(folder + "/status.json")


def wait_until(condition, seconds=300):
    end = time.time() + seconds
    while not condition():
        if time.time() > end:
            return False
        time.sleep(0.2)
    return True


def mattes(folder):
    return len([n for n in os.listdir(folder + "/matte") if n.endswith(".exr")]) if os.path.isdir(folder + "/matte") else 0


def test_three_jobs(root):
    queue = root + "/queue"
    jobs = [make_job(root, "one"), make_job(root, "broken", last=999), make_job(root, "three")]
    for job in jobs:
        ma2_queue.add(queue, job + "/job.json")
    check("added jobs are waiting", [state(j) for j in jobs] == ["waiting"] * 3)

    first = ma2_queue.start(queue)
    started = wait_until(lambda: state(jobs[0]) == "running")
    second = ma2_queue.start(queue)
    second.wait(timeout=30)
    check("a second queue process exits at once", started and first.poll() is None)
    late = make_job(root, "late")
    ma2_queue.add(queue, late + "/job.json")
    first.wait(timeout=300)

    check("three jobs, one broken: the other two finish",
          [state(j) for j in jobs] == ["done", "failed", "done"] and mattes(jobs[0]) == mattes(jobs[2]) == 5,
          str([ma2_queue.job_state(j) for j in jobs])[:200])
    check("the broken job says why", "missing frame" in status(jobs[1])["detail"])
    check("a job added while the queue runs is picked up", state(late) == "done")
    spans = sorted((status(j)["started"], status(j)["finished"]) for j in jobs + [late])
    check("one job at a time", all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
    check("no tickets left and the lock is free",
          not ma2_queue.tickets_in(queue) and not ma2_queue.queue_running(queue))


def test_cancel(root):
    queue = root + "/queue"
    running, waiting = make_job(root, "running", last=29), make_job(root, "waiting")
    for job in (running, waiting):
        ma2_queue.add(queue, job + "/job.json")
    p = ma2_queue.start(queue)
    wait_until(lambda: ma2_queue.job_state(running)[1].endswith("%"))
    ma2_queue.cancel(waiting)
    ma2_queue.cancel(running)
    p.wait(timeout=300)
    check("cancel stops the running job", state(running) == "cancelled" and mattes(running) == 0,
          str(ma2_queue.job_state(running)))
    check("a cancelled waiting job never starts",
          state(waiting) == "cancelled" and not os.path.exists(waiting + "/worker_log.txt"))


def test_dead_queue(root):
    queue = root + "/queue"
    dead, after = make_job(root, "dead"), make_job(root, "after")
    for job in (dead, after):
        ma2_queue.add(queue, job + "/job.json")
    ma2_queue.set_status(dead, "running")  # as left by a queue and worker that both died
    ma2_queue.start(queue).wait(timeout=300)
    check("a job left running by a dead process is marked failed",
          state(dead) == "failed" and "stopped without finishing" in status(dead)["detail"])
    check("the queue carries on after it", state(after) == "done")

    orphan, after = make_job(root, "orphan", last=29), make_job(root, "after2")
    for job in (orphan, after):
        ma2_queue.add(queue, job + "/job.json")
    ma2_queue.start(queue)
    wait_until(lambda: ma2_queue.job_state(orphan)[1].endswith("%"))
    with open(queue + "/queue.lock") as f:
        os.kill(int(f.read()), signal.SIGTERM)  # the queue only, not its worker
    wait_until(lambda: not ma2_queue.queue_running(queue), 30)
    ma2_queue.start(queue).wait(timeout=300)
    check("a new queue waits for a worker that outlived the old one",
          state(orphan) == "done" and mattes(orphan) == 30, str(ma2_queue.job_state(orphan)))
    check("and then runs the next job after it",
          state(after) == "done" and status(after)["started"] >= status(orphan)["finished"])


def test_unreadable(root):
    queue = root + "/queue"
    job = make_job(root, "locked")
    ma2_queue.add(queue, job + "/job.json")
    good = open(job + "/status.json").read()
    with open(job + "/status.json", "w") as f:
        f.write("{")  # stands for a status file that cannot be read for a while
    p = ma2_queue.start(queue)
    time.sleep(5)
    with open(job + "/status.json", "w") as f:
        f.write(good)
    p.wait(timeout=300)
    check("a job whose file cannot be read for a while still runs", state(job) == "done",
          str(ma2_queue.job_state(job)))


def test_same_instant(root):
    """Jobs added within one clock tick must all get a ticket, in the order they were added."""
    queue = root + "/queue"
    jobs = [make_job(root, name) for name in ("first", "second", "third")]
    real = time.time_ns
    frozen = real()
    ma2_queue.time.time_ns = lambda: frozen        # a clock that stands still
    try:
        for job in jobs:
            ma2_queue.add(queue, job + "/job.json")
    finally:
        ma2_queue.time.time_ns = real
    order = [os.path.basename(os.path.dirname(ma2_queue.load_json(t)["job"])) for t in ma2_queue.tickets_in(queue)]
    check("jobs added at the same instant all stay queued, in order", order == ["first", "second", "third"], str(order))
    for job in jobs:
        ma2_queue.cancel(job)


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for test in (test_same_instant, test_three_jobs, test_cancel, test_dead_queue, test_unreadable):
            folder = os.path.join(tmp, test.__name__).replace("\\", "/")
            os.makedirs(folder)
            seen = len(results)
            test(folder)
            if not all(results[seen:]):
                with open(folder + "/queue/queue_log.txt") as f:
                    print(f.read())
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
