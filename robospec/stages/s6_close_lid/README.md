# s6_close_lid

Close the lid. Not started; the stage class goes in `stage.py` (see the robospec README).

An ACT checkpoint trained on this subtask's demos is pinned in `robospec/models.json`;
`python -m robospec.tools.fetch_models --stage s6_close_lid` puts it in `config/model/`. It is untested as a
stage: in an earlier chained test it drove back and shut the lid.
