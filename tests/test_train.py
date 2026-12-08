import random

from src.train import set_seeds


def test_set_seeds_leaves_python_random_alone():
    """MLflow draws trace ids from ``random``; re-seeding it made every trace id identical."""
    random.seed(1)
    expected = random.random()
    random.seed(1)
    set_seeds()
    assert random.random() == expected
