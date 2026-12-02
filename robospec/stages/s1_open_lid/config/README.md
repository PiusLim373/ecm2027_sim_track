# s1_open_lid config

- `act.json`: hand-edited. ACT checkpoint folder (relative to here), device, temporal ensembling, and the
  fixed time after which the stage counts as done.
- `model/`: the checkpoint's inference files, from `python -m robospec.tools.fetch_models` (the revision pinned in
  `robospec/models.json`). Gitignored (too big for git).
