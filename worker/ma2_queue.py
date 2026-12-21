"""
Runs MatAnyone2 jobs one at a time, so that only one solve uses the GPU.

Nuke and the command line tool only add jobs; this is the only thing that starts
workers. It exits when nothing is left to do, and adding a job starts it again.

  python ma2_queue.py --queue <queue folder>              run the waiting jobs
  python ma2_queue.py --queue <queue folder> --add a.json b.json

A job folder (the one holding job.json) gets:
  status.json      waiting | running | done | failed | cancelled, with a detail line
  worker_log.txt   what the worker printed
  cancel           written to stop the job

The queue folder holds one small ticket per unfinished job, queue.lock and
queue_log.txt. Only the standard library is used, so Nuke can import this file.
"""
import argparse
import json
import os
import subprocess
import sys
import time

WAITING, RUNNING, DONE, FAILED, CANCELLED = "waiting", "running", "done", "failed", "cancelled"
STOPPED_DETAIL = "the worker stopped without finishing - see worker_log.txt"
LOCK_AT = 1 << 20  # lock a byte far past the end, so the process ID stays readable
READ_TRIES = 30  # seconds the queue keeps trying a file it cannot read
NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ma2_worker.py")


# ----------------------------------------------------------------------------- locks
def try_lock(path):
    """
    Lock a file, returning a handle to keep open, or None if another process has
    it. The system drops the lock when the process ends, however it ends.
    """
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        if sys.platform.startswith("win"):
            import msvcrt
            os.lseek(fd, LOCK_AT, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    return fd


def is_locked(path):
    if not os.path.isfile(path):
        return False
    fd = try_lock(path)
    if fd is None:
        return True
    os.close(fd)
    return False


def queue_running(queue_dir):
    return is_locked(os.path.join(queue_dir, "queue.lock"))


# ----------------------------------------------------------------------------- files
def patiently(action):
    """Windows briefly refuses to replace or remove a file another process is reading."""
    for attempt in range(50):
        try:
            return action()
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)


def write_json(path, data):
    tmp = "%s.%d.tmp" % (path, os.getpid())
    with open(tmp, "w") as f:
        json.dump(data, f)
    patiently(lambda: os.replace(tmp, path))


class Unreadable(Exception):
    """A file that is there but cannot be read just now."""


def load_json(path):
    """The file's contents, or None if there is no such file."""
    def load():
        with open(path) as f:
            return json.load(f)
    try:
        return patiently(load)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise Unreadable("%s: %s: %s" % (path, type(e).__name__, e))


def read_json(path):
    try:
        return load_json(path)
    except Unreadable:
        return None


def set_status(job_dir, state, detail="", **times):
    path = os.path.join(job_dir, "status.json")
    status = read_json(path) or {}
    status.update(times, state=state, detail=detail)
    write_json(path, status)


def log_lines(job_dir):
    try:
        with open(os.path.join(job_dir, "worker_log.txt"), encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def log_result(job_dir):
    """(state, detail) from the worker's last DONE or ERROR line, or None."""
    for line in reversed(log_lines(job_dir)):
        if line.startswith("DONE"):
            return DONE, line[5:]
        if line.startswith("ERROR"):
            return (CANCELLED if line[6:] == "cancelled" else FAILED), line[6:]
    return None


def job_state(job_dir):
    """('none' or a state, detail). The detail of a running job is its progress."""
    status = read_json(os.path.join(job_dir, "status.json")) if job_dir else None
    if not status:
        return "none", "not solved"
    if status["state"] != RUNNING:
        return status["state"], status["detail"]
    for line in reversed(log_lines(job_dir)):
        if line.startswith("PROGRESS"):
            done, total = line.split()[1:3]
            return RUNNING, "%d%%" % (100 * int(done) // max(1, int(total)))
    return RUNNING, "starting"


# ----------------------------------------------------------------------------- jobs
_last_stamp = 0


def ticket_name():
    """A file name that is new and sorts after the last one this process made.

    The Windows clock can give two calls the same time, and two jobs with the same name would mean the
    second overwrites the first, which would then never run."""
    global _last_stamp
    _last_stamp = max(time.time_ns(), _last_stamp + 1)
    return "%020d_%d.json" % (_last_stamp, os.getpid())


def add(queue_dir, job_path):
    """Put a job.json in the queue. It runs when a queue process gets to it."""
    job_path = os.path.abspath(job_path)
    job_dir = os.path.dirname(job_path)
    tickets = os.path.join(queue_dir, "jobs")
    os.makedirs(tickets, exist_ok=True)
    for old in ("cancel", "worker_log.txt"):  # left by an earlier run of this folder
        if os.path.exists(os.path.join(job_dir, old)):
            os.remove(os.path.join(job_dir, old))
    set_status(job_dir, WAITING, added=time.time(), started=None, finished=None)
    write_json(os.path.join(tickets, ticket_name()), {"job": job_path})


def cancel(job_dir):
    """A waiting job never starts; a running one stops at the worker's next frame."""
    open(os.path.join(job_dir, "cancel"), "w").close()
    if job_state(job_dir)[0] == WAITING:
        set_status(job_dir, CANCELLED, "cancelled", finished=time.time())


def start(queue_dir, python=sys.executable, worker=WORKER, env=None):
    """Start a queue process in the background. It exits at once if one is running."""
    os.makedirs(queue_dir, exist_ok=True)
    cmd = [python, "-u", os.path.abspath(__file__), "--queue", queue_dir, "--worker", worker]
    with open(os.path.join(queue_dir, "queue_log.txt"), "a") as log:
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                env=env, creationflags=NO_WINDOW)


# ----------------------------------------------------------------------------- running
def tickets_in(queue_dir):
    folder = os.path.join(queue_dir, "jobs")
    try:
        return [os.path.join(folder, n) for n in sorted(os.listdir(folder)) if n.endswith(".json")]
    except OSError:
        return []


def run_job(job_path, worker):
    job_dir = os.path.dirname(job_path)
    status = load_json(os.path.join(job_dir, "status.json"))
    if not status or status["state"] not in (WAITING, RUNNING):
        print("skipped %s: %s" % (job_dir, status["state"] if status else "no status"), flush=True)
        return  # cancelled, or the folder was deleted
    lock = os.path.join(job_dir, "worker.lock")

    if status["state"] == RUNNING:
        # An earlier queue process died. Its worker may still be going.
        while is_locked(lock):
            time.sleep(1)
    elif os.path.exists(os.path.join(job_dir, "cancel")):
        return set_status(job_dir, CANCELLED, "cancelled", finished=time.time())
    else:
        set_status(job_dir, RUNNING, started=time.time())
        cmd = [sys.executable, "-u", worker, "--job", job_path, "--lock", lock]
        with open(os.path.join(job_dir, "command.txt"), "w") as f:
            f.write(subprocess.list2cmdline(cmd))
        with open(os.path.join(job_dir, "worker_log.txt"), "w") as log:
            subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                           creationflags=NO_WINDOW)

    state, detail = log_result(job_dir) or (FAILED, STOPPED_DETAIL)
    set_status(job_dir, state, detail, finished=time.time())
    print("%s %s: %s" % (state, job_dir, detail), flush=True)


def run(queue_dir, worker=WORKER):
    os.makedirs(queue_dir, exist_ok=True)
    lock_path = os.path.join(queue_dir, "queue.lock")
    while True:
        for _ in range(20):  # someone checking the lock holds it for a moment
            lock = try_lock(lock_path)
            if lock is not None:
                break
            time.sleep(0.05)
        else:
            return  # another queue process is running
        try:
            unread = 0
            while tickets_in(queue_dir):
                ticket = tickets_in(queue_dir)[0]
                job_path = None
                try:
                    data = load_json(ticket)
                    if data:
                        job_path = data["job"]
                        run_job(job_path, worker)
                    unread = 0
                except Unreadable as e:  # never drop a job because of one bad read
                    print("cannot read %s" % e, flush=True)
                    unread += 1
                    if unread < READ_TRIES:
                        time.sleep(1)
                        continue
                    print("gave up on %s" % ticket, flush=True)
                    unread = 0
                except Exception as e:  # one broken job must not stop the others
                    print("error %s: %s: %s" % (job_path, type(e).__name__, e), flush=True)
                    if job_path and os.path.isdir(os.path.dirname(job_path)):
                        set_status(os.path.dirname(job_path), FAILED, "queue: %s" % e, finished=time.time())
                patiently(lambda: os.remove(ticket))
        finally:
            os.close(lock)
        # A job added while the lock was still held would otherwise be missed.
        if not tickets_in(queue_dir):
            return


def main():
    p = argparse.ArgumentParser(description="MatAnyone2 job queue")
    p.add_argument("--queue", required=True, help="queue folder")
    p.add_argument("--worker", default=WORKER)
    p.add_argument("--add", nargs="+", metavar="JOB.json", help="add these jobs before running")
    a = p.parse_args()
    for job_path in a.add or []:
        add(a.queue, job_path)
    run(a.queue, a.worker)


if __name__ == "__main__":
    main()
