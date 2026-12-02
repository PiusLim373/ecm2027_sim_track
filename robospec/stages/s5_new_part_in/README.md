# s5_new_part_in

Put the new part into the chamber. Not started; the stage class goes in `stage.py` (see the robospec README).

An ACT checkpoint trained on this subtask's demos is pinned in `robospec/models.json`;
`python -m robospec.tools.fetch_models --stage s5_new_part_in` puts it in `config/model/`. It is untested as a
stage: in an earlier chained test it hovered at the new part without grasping.
