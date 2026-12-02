"""Run physical-convention, detection and optional city18 integration checks."""
import argparse
from pathlib import Path
import unittest


def parse_args():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verbosity',type=int,default=2,choices=[0,1,2])
    return parser.parse_args()


def main():
    args=parse_args()
    suite=unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/'tests'))
    result=unittest.TextTestRunner(verbosity=args.verbosity).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
