# team-log

The team's live log: who is working on what **right now**, and everything anyone has **tried**
(worked, failed, partial, abandoned), with the numbers and where the details are.

This branch is never checked out or merged. `teamlog.py` reads and writes it from whatever branch
you're on, without touching your files. Every entry is pushed straight away, so it doesn't wait for
anyone's next commit.

## Set up (once per machine, from inside the repo)

    git fetch origin team-log
    git show origin/team-log:teamlog.py > ~/teamlog.py
    python ~/teamlog.py whoami <your first name>

## Use

| When | Command |
|---|---|
| Starting a session | `python ~/teamlog.py show` |
| Before trying an idea | `python ~/teamlog.py search <words>` |
| Starting / switching work | `python ~/teamlog.py now "what you're doing" --files <paths> --needs "<anything you're waiting on>"` |
| Something finished, good or bad | `python ~/teamlog.py tried "what" --result failed --why "..." --numbers "..." --where <file or run folder> --area <keeper/imitation/manager/outfield/engine>` |
| Stopping for a while | `python ~/teamlog.py now --clear` |

`--result` is one of `worked`, `failed`, `partial`, `abandoned`. Failures are the most useful
entries: they stop someone else spending a day on the same dead end.

## Files

- `now/<name>.md`: one per person, replaced on each `now`. Older than 3 days shows as STALE.
- `tried/<name>.jsonl`: one line per entry, append only.
- `tried/_seed.jsonl`: findings already in the repo's logs, copied in on 2026-12-06 (each line
  names the file it came from).

Each person writes only their own files, so entries never clash. If two people push at the same
moment, the script refetches and retries. With no connection, the entry is kept in
`.git/teamlog_pending.json` and sent with your next command.

To get a newer `teamlog.py`, rerun the two set-up lines above.
