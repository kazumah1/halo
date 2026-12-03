"""Train the EEG tool policy with Halo environmental GRPO."""

from halo.entrypoints.script import with_distributed_teardown
from projects.eeg.environment.native import register_eeg_environments
from scripts.training.grpo.environmental import main

if __name__ == "__main__":
    register_eeg_environments()
    with_distributed_teardown(main)()
