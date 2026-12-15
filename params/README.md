# params/

Trained checkpoints are not kept in the repository.

`train_paper.py` writes them as `paper_<head>_fold<N><tag>.params`, each
carrying the architecture configuration it was trained with, so inference
rebuilds the same model.

To produce them:

    bash run_all.sh            # demo end to end
    sbatch slurm/slurm_train_paper.sh   # one job per fold

A checkpoint written before a given architecture flag existed does not record
that flag. `predict.py` warns when it loads one and assumes the default.
