import argparse
import os

os.environ.setdefault('MPLBACKEND', 'Agg')

from evaluate import stage_evaluate, stage_geometry, stage_regeval
from report import all_figures
from train.files import load_config, log
from train.stages import (
    stage_anchors, stage_data, stage_download, stage_hmm, stage_regularize, stage_synthetic, stage_train)

def stage_report(cfg):
    all_figures(cfg)

STAGES = dict(download=stage_download, data=stage_data, hmm=stage_hmm, synthetic=stage_synthetic, train=stage_train,
              anchors=stage_anchors, regularize=stage_regularize, evaluate=stage_evaluate, geometry=stage_geometry,
              regeval=stage_regeval, report=stage_report)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='config.yaml')
    ap.add_argument('--smoke', action='store_true', help='tiny settings on a generated fixture, no data needed')
    ap.add_argument('--stages', default=','.join(s for s in STAGES if s != 'download'))
    ap.add_argument('--artifacts', default=None, help='output directory (default outputs/<name>)')
    ap.add_argument('--data', default=None, help='path of the NWB file (default data/<file named in the config>)')
    a = ap.parse_args()
    cfg = load_config(a.config, a.artifacts, a.data, a.smoke)
    for name in a.stages.split(','):
        log(f'=== {name}')
        STAGES[name](cfg)

if __name__ == '__main__':
    main()
