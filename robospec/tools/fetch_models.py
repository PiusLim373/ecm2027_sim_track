"""Download the stages' models pinned in robospec/models.json into robospec/stages/<stage>/config/model/.

usage (repo root, any env with huggingface_hub, e.g. the LeRobot env): python -m robospec.tools.fetch_models [--stage NAME ...]
Skips a stage whose folder already holds its pinned revision. Run after every git pull that changes models.json,
and when building the policy image: the policy itself never downloads anything.
"""
import argparse

from robospec.tools import hf_models as hm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", action="append", help="only this stage (repeatable); default: all in models.json")
    a = p.parse_args()
    models = hm.load()
    got = hm.fetch(models, stages=a.stage)
    for s in a.stage or list(models):
        print(f"[fetch_models] {s}: {'downloaded' if s in got else 'up to date'} -> {hm.local_dir(s).relative_to(hm.ROBOSPEC.parent)}")


if __name__ == "__main__":
    main()
