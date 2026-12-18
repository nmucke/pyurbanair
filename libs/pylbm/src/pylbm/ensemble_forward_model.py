import logging
import pathlib
from typing import Optional

from pyurbanair.base_ensemble_forward_model import BaseEnsembleForwardModel

from .forward_model import ForwardModel
from .utils.forward_model_utils import create_new_forward_model

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class EnsembleForwardModel(BaseEnsembleForwardModel):
    """
    Ensemble forward model class for LBM.

    The ensemble forward model manages multiple ForwardModel instances
    and runs them in parallel or sequentially.
    """

    def __init__(
        self,
        forward_model: ForwardModel,
        ensemble_size: int = 10,
        temp_dir: Optional[pathlib.Path] = None,
        results_dir: Optional[pathlib.Path] = None,
        num_parallel_processes: int = 1,
        num_cpus_per_process: int = 1,
        failure: Optional[dict] = None,
    ) -> None:
        """
        Initialize the EnsembleForwardModel.

        Args:
            forward_model: The forward model to use as a template.
            ensemble_size: Number of ensemble members.
            temp_dir: Temporary directory for ensemble experiments.
            results_dir: Directory where results will be saved.
            num_parallel_processes: Number of parallel processes to use.
            num_cpus_per_process: Number of CPUs each worker is pinned to (Linux
                only); set it to at least the forward model's ``ncpu`` (its
                OpenMP thread count). Advice only, not checked.
            failure: Failure-handling policy mapping (see
                ``BaseEnsembleForwardModel``).
        """
        super().__init__(
            forward_model=forward_model,
            ensemble_size=ensemble_size,
            results_dir=results_dir,
            num_parallel_processes=num_parallel_processes,
            num_cpus_per_process=num_cpus_per_process,
            temp_dir=temp_dir,
            failure=failure,
        )

    def _create_new_forward_model(  # type: ignore[override, unused-ignore]
        self,
        forward_model: ForwardModel,  # type: ignore[override, unused-ignore]
        experiment_base_dir: pathlib.Path,
        experiment_name: str,
    ) -> ForwardModel:
        """Create a new forward model for the ensemble."""
        return create_new_forward_model(
            forward_model,
            experiment_base_dir,
            experiment_name,
        )


LbmEnsembleForwardModel = EnsembleForwardModel
