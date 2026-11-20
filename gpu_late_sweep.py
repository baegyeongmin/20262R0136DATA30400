"""Boundary follow-up: CE weight1 won the original grid at its upper limit.

This separately stamped grid leaves the frozen fusion implementation unchanged.
Use the same CLI as gpu_late_fusion.py with a NEW run directory. Selection remains
development-biased. Test uses the fixed selected weights and exact same provenance.
"""
from pathlib import Path
import json
import sys
import gpu_late_fusion as late
from gpu_experiment import digest

late.GRID = {'word': (.5, 1., 1.5), 'category': (0., .1, .25, .5),
             'ce': (0., .5, 1., 1.5, 2., 3.), 'ltr': (0., .5, 1., 2.)}
original_terms = late.build_terms


def stamped_terms(args, split):
    pool, ids, terms, provenance = original_terms(args, split)
    return pool, ids, terms, {**provenance,
        'sweep_code_sha256': digest(Path(__file__)),
        'sweep_grid': {name: list(values) for name, values in late.GRID.items()}}


late.build_terms = stamped_terms
if __name__ == '__main__':
    if 'self-test' in sys.argv:
        # The parent test asserts its original grid's cardinality. Check this
        # wrapper's declared bounds separately; ranking/provenance code is reused.
        assert len(late.GRID['word']) * len(late.GRID['category']) * len(late.GRID['ce']) == 72
        config = {'grid': {name: list(values) for name, values in late.GRID.items()}}
        assert json.loads(json.dumps(config)) == config
        print('{"self_test_passed":1,"grid_trials_without_ltr":72}')
    else:
        sys.exit(late.main())
