import numpy as np

from training.case_causal_convergence import policies
from training.convergence_pilot import batches


def test_traversal_visits_every_index_including_short_batch(monkeypatch):
    monkeypatch.setattr("training.convergence_pilot.collate", tuple)
    pool = np.arange(2505)
    result = list(batches(pool, pool, "case", seed=43))
    assert len(result)==314
    assert len(result[-1])==1
    assert sorted(x for batch in result for x in batch)==pool.tolist()


def test_selection_excludes_initial_weights_and_breaks_ties_early():
    rows = [{"epoch":i,"criterion":s} for i,s in enumerate([.1,.3,.2,.2,.4])]
    assert policies(rows)=={"selected":2,"first_traversal":1,"fixed_two":2,"final":4}
