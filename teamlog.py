#!/usr/bin/env python3
"""teamlog: the team's live log of who is doing what right now, and what has been tried.

Lives on its own branch, `team-log`, which nobody checks out or merges. This script reads and
writes it from whatever branch you are on, without touching your working tree. Every write is
pushed at once, so the others see it on their next command, not at your next commit.

Get it (any branch, no merge):
    git fetch origin team-log && git show origin/team-log:teamlog.py > ~/teamlog.py

Use it (from inside the repo):
    python ~/teamlog.py whoami rolando                 # once per machine
    python ~/teamlog.py show                           # everyone's "now" + what was tried lately
    python ~/teamlog.py search kick weight             # has anyone tried this?
    python ~/teamlog.py now "DAgger run 8: stacked frames" --files mappo/ --needs "nothing"
    python ~/teamlog.py now --clear
    python ~/teamlog.py tried "kick weight 100" --result failed \\
        --why "over-fires: 29% predicted vs 2.4% real" --where outfield/checkpoint_log.md --area imitation

Files on the branch: now/<name>.md (one per person, overwritten), tried/<name>.jsonl (one line
per thing tried, append only). Each person writes only their own files, so writes never clash;
if two people push at the same moment, the loser refetches and retries (up to 5 times). With no
network, the write is queued in .git/teamlog_pending.json and sent on the next command.

Standard library only. Python 3.8+.
"""
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile

BRANCH = "team-log"
REMOTE = os.environ.get("TEAMLOG_REMOTE", "origin")
REF = f"refs/remotes/{REMOTE}/{BRANCH}"
RESULTS = ("worked", "failed", "partial", "abandoned")
STALE_DAYS = 3


class GitError(RuntimeError):
    pass


def git(*args, stdin=None, env=None, check=True):
    r = subprocess.run(["git", *args], input=stdin, capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    if check and r.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout if check else r


def now_utc():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)


def fetch():
    r = git("fetch", "-q", REMOTE, f"+refs/heads/{BRANCH}:{REF}", check=False)
    return r.returncode == 0


def head(ref=REF):
    r = git("rev-parse", "-q", "--verify", ref + "^{commit}", check=False)
    return r.stdout.strip() or None


def read(path, ref=REF):
    r = git("show", f"{ref}:{path}", check=False)
    return r.stdout if r.returncode == 0 else None


def names(folder, ref=REF):
    r = git("ls-tree", "--name-only", f"{ref}:{folder}", check=False)
    return r.stdout.split() if r.returncode == 0 else []


def who():
    r = git("config", "teamlog.name", check=False)
    name = r.stdout.strip()
    if not name:
        sys.exit("Tell teamlog who you are first:  python teamlog.py whoami <your first name>")
    return name


def pending_path():
    return os.path.join(git("rev-parse", "--git-common-dir").strip(), "teamlog_pending.json")


def load_pending():
    p = pending_path()
    return json.load(open(p)) if os.path.exists(p) else []


def save_pending(ops):
    p = pending_path()
    if ops:
        json.dump(ops, open(p, "w"), indent=1)
    elif os.path.exists(p):
        os.remove(p)


def commit_env(name):
    env = {}
    if not git("config", "user.name", check=False).stdout.strip():
        env.update(GIT_AUTHOR_NAME=name, GIT_COMMITTER_NAME=name)
    if not git("config", "user.email", check=False).stdout.strip():
        env.update(GIT_AUTHOR_EMAIL=f"{name}@teamlog", GIT_COMMITTER_EMAIL=f"{name}@teamlog")
    return env


def apply(ops, parent, name):
    """Build one commit on top of `parent` with every op applied; return its id."""
    fd, idx = tempfile.mkstemp(prefix="teamlog_index_")
    os.close(fd)
    os.remove(idx)
    env = {"GIT_INDEX_FILE": idx}
    try:
        git("read-tree", parent, env=env)
        for op in ops:
            old = read(op["path"], parent) or ""
            if op["mode"] == "append":
                text = old + ("" if not old or old.endswith("\n") else "\n") + op["text"]
            else:
                text = op["text"]
            blob = git("hash-object", "-w", "--stdin", stdin=text).strip()
            git("update-index", "--add", "--cacheinfo", f"100644,{blob},{op['path']}", env=env)
        tree = git("write-tree", env=env).strip()
    finally:
        if os.path.exists(idx):
            os.remove(idx)
    msg = "; ".join(op["msg"] for op in ops)
    return git("commit-tree", tree, "-p", parent, "-m", msg, env=commit_env(name)).strip()


def write(ops, name, tries=5):
    """Push ops to the branch. Returns True if sent, False if queued for later."""
    ops = load_pending() + ops
    if not ops:
        return True
    for _ in range(tries):
        if not fetch():
            save_pending(ops)
            return False
        parent = head()
        if not parent:
            sys.exit(f"No '{BRANCH}' branch on '{REMOTE}'. Ask whoever set up teamlog.")
        c = apply(ops, parent, name)
        r = git("push", "-q", REMOTE, f"{c}:refs/heads/{BRANCH}", check=False)
        if r.returncode == 0:
            git("update-ref", REF, c)
            save_pending([])
            return True
        err = r.stderr.lower()
        if not any(w in err for w in ("rejected", "fetch first", "non-fast-forward", "stale info")):
            save_pending(ops)
            return False
    save_pending(ops)
    return False


def report(sent):
    print("saved and pushed" if sent else
          "no connection: saved on this machine, it will be sent with your next teamlog command")


# ----- reading -----------------------------------------------------------------------------------

def parse_now(text):
    d = {}
    for line in text.splitlines():
        if ":" in line and not line.startswith("#"):
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()
    return d


def age(iso):
    try:
        t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return now_utc() - t


def fmt_age(d):
    if d is None:
        return "?"
    h = d.total_seconds() / 3600
    return f"{int(h * 60)} min ago" if h < 1 else f"{h:.0f} h ago" if h < 48 else f"{d.days} days ago"


def all_tried():
    rows = []
    for f in names("tried"):
        for line in (read(f"tried/{f}") or "").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return sorted(rows, key=lambda r: r.get("when", ""), reverse=True)


def fmt_tried(r):
    s = f"{r.get('when', '')[:10]}  {r.get('who', '?'):<8} {r.get('result', '?').upper():<9} {r.get('what', '')}"
    for k, label in (("why", "why"), ("numbers", "numbers"), ("where", "where"), ("area", "area")):
        if r.get(k):
            s += f"\n{'':30}{label}: {r[k]}"
    return s


def online_note():
    if not fetch():
        print(f"(offline: showing the copy from your last fetch)\n")
    if not head():
        sys.exit(f"No '{BRANCH}' branch found. Run: git fetch {REMOTE} {BRANCH}")


def cmd_show(a):
    online_note()
    print("== NOW (what each person is on) ==")
    for f in sorted(names("now")):
        d = parse_now(read(f"now/{f}") or "")
        ag = age(d.get("updated", ""))
        stale = " (STALE: may be out of date)" if ag and ag.days >= STALE_DAYS else ""
        print(f"\n{f[:-3]}  [{fmt_age(ag)}{stale}]")
        for k in ("doing", "files", "needs"):
            if d.get(k):
                print(f"  {k}: {d[k]}")
    keep = dt.timedelta(days=a.days)
    rows = [r for r in all_tried() if a.all or (age(r.get("when", "")) or dt.timedelta(9999)) <= keep]
    print(f"\n== TRIED ({'all' if a.all else f'last {a.days} days'}: {len(rows)}) ==")
    for r in rows:
        print(fmt_tried(r))
    pend = load_pending()
    if pend:
        print(f"\n{len(pend)} of your entries not sent yet (no connection last time).")


def cmd_search(a):
    online_note()
    words = [w.lower() for w in a.words]
    hits = [r for r in all_tried() if all(w in json.dumps(r).lower() for w in words)]
    for f in sorted(names("now")):
        text = read(f"now/{f}") or ""
        if all(w in text.lower() for w in words):
            print(f"NOW {f[:-3]}: {parse_now(text).get('doing', '')}")
    for r in hits:
        print(fmt_tried(r))
    if not hits:
        print("nothing tried matches: " + " ".join(a.words))


# ----- writing -----------------------------------------------------------------------------------

def cmd_whoami(a):
    n = a.name.strip().lower()
    if not n.replace("-", "").replace("_", "").isalnum():
        sys.exit("use a plain name: letters, digits, - or _")
    git("config", "teamlog.name", n)
    print(f"you are '{n}' in teamlog (saved in this repo's git config)")


def cmd_now(a):
    n = who()
    t = now_utc().isoformat()
    if a.clear:
        text = f"# {n}\nupdated: {t}\ndoing: (nothing right now)\n"
    elif a.text:
        text = f"# {n}\nupdated: {t}\ndoing: {a.text}\n"
        if a.files:
            text += f"files: {a.files}\n"
        if a.needs:
            text += f"needs: {a.needs}\n"
    else:
        sys.exit('say what you are doing: teamlog now "..."   (or --clear)')
    report(write([{"path": f"now/{n}.md", "mode": "replace", "text": text, "msg": f"{n}: now"}], n))


def cmd_tried(a):
    n = who()
    row = {"when": now_utc().isoformat(), "who": n, "what": a.what, "result": a.result}
    for k in ("why", "numbers", "where", "area"):
        if getattr(a, k):
            row[k] = getattr(a, k)
    op = {"path": f"tried/{n}.jsonl", "mode": "append", "text": json.dumps(row) + "\n",
          "msg": f"{n}: tried ({a.result}) {a.what[:60]}"}
    report(write([op], n))


def cmd_sync(a):
    n = who()
    pend = load_pending()
    if not pend:
        print("nothing waiting to be sent")
        return
    report(write([], n))


def main(argv=None):
    p = argparse.ArgumentParser(prog="teamlog", description=__doc__.split("\n\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("whoami", help="set your name (once per machine)")
    q.add_argument("name")
    q = s.add_parser("show", help="everyone's now + what was tried")
    q.add_argument("--days", type=int, default=14)
    q.add_argument("--all", action="store_true")
    q = s.add_parser("search", help="search everything tried and everyone's now")
    q.add_argument("words", nargs="+")
    q = s.add_parser("now", help="say what you are working on (replaces your last one)")
    q.add_argument("text", nargs="?")
    q.add_argument("--files", help="files / folders you are changing")
    q.add_argument("--needs", help="anything you are waiting on from someone")
    q.add_argument("--clear", action="store_true")
    q = s.add_parser("tried", help="log something tried, whatever the result")
    q.add_argument("what")
    q.add_argument("--result", required=True, choices=RESULTS)
    q.add_argument("--why", help="one line: why it worked / failed")
    q.add_argument("--numbers", help="the key numbers, with ± SE and n if you have them")
    q.add_argument("--where", help="file, run folder or commit with the details")
    q.add_argument("--area", help="e.g. keeper, imitation, manager, outfield, engine")
    s.add_parser("sync", help="send entries queued while offline")
    a = p.parse_args(argv)
    if git("rev-parse", "--is-inside-work-tree", check=False).returncode != 0:
        sys.exit("run teamlog from inside the repo")
    if a.cmd in ("show", "search") and load_pending():
        try:
            write([], who())
        except SystemExit:
            pass
    {"whoami": cmd_whoami, "show": cmd_show, "search": cmd_search, "now": cmd_now,
     "tried": cmd_tried, "sync": cmd_sync}[a.cmd](a)


if __name__ == "__main__":
    main()
