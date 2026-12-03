"""Koopman spectral analysis of L63 system: Resolvent compactification."""

import jax
import jax.numpy as jnp
import nlsa.jax.distance as dst
import nlsa.jax.kernels as knl
import nlsa.jax.koopman as koop
import nlsa.jax.vector_algebra as vec
import nlsa.jax.scalars as scls
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from functools import partial
from jax import Array
from nlsa.function_algebra import compose2
from nlsa.io_actions import IO, h5it, npyit, pickleit, plotit, plotem, timeit
from nlsa.jax.kernels import (
    BsKernelPars,
    ConePars,
    DmKernelPars,
    KernelEigen,
    KernelEigenShardings,
    KernelPars,
    TuneInfo,
    TunePars,
)
from nlsa.jax.koopman import (
    KoopmanEigen,
    KoopmanEigenShardings,
    KoopmanParsTransf,
    IntegralTransformShardings,
)
from nlsa.jax.sharding import NamedSharder
from nlsa.jax.utils import fst
from nlsa.jax.vector_algebra import L2FnAlgebraShardings
from nlsa_models import lorenz63 as l63
from nlsa_models.lorenz63 import Data, DataPars, SkillScores
from pathlib import Path
from tabulate import tabulate
from typing import Literal, TypedDict


class Experiment(StrEnum):
    """Experiments provided in this script."""

    A100_EIGH = auto()
    """Runs on 40GB A100 GPU using eigh direct kernel eigenvalue solver."""

    A100_EIGSH = auto()
    """Runs on 40GB A100 GPU using eigsh iterative kernel eigenvalue solver."""

    A100_EIGSH_4GPU = auto()
    """Runs on 4 40GB A100s using eigsh iterative kernel eigenvalue solver.."""

    H200_EIGSH = auto()
    """Runs on 140GB H200 using eigsh iterative kernel eigenvalue solver."""

    TEST = auto()
    """Test case."""


type Plots = Literal[
    "all",
    "bandwidth_tuning",
    "bandwidth_func",
    "kernel_tuning",
    "laplacian_spec",
    "kernel_eigen",
    "integral_transf_mat",
    "generator_spec",
    "koopman_eigen",
    "running_pred",
    "pred_timeseries",
    "skill_scores",
]

EXPERIMENT: Experiment = Experiment.TEST
IDX_GPU: int | Sequence[int] | None = None
XLA_MEM_FRACTION: str | None = "0.97"
XLA_GPU_AUTOTUNE_LEVEL: Literal[0, 1, 2, 3, 4] = 4
JAX_CACHE_DIR: str | None = "jax_cache"
FP: Literal["f32", "f64"] = "f32"
CONE_KERNEL: bool = False
KERNEL_NORMALIZATION: Literal["diffusion_maps", "bistochastic"] = (
    "diffusion_maps"
)
INTEGRAL_TRANSFORM: Literal["gauss", "laplace"] = "gauss"
MATPLOTLIB_BACKEND: Literal["Agg"] | None = None
OUTPUT_DATA_DIR = "examples/lorenz63/data"
NUM_TABULATE = 40
NUM_PLT_TST: int | None = None
GENERATE_DATA_MODE: Literal["calc", "calcsave", "read"] = "read"
TUNE_KERNEL_MODE: Literal["calc", "calcsave", "read"] = "read"
KERNEL_EIGEN_MODE: Literal["calc", "calcsave", "read"] = "read"
INTEGRAL_TRANSFORM_MATRIX_MODE: Literal["calc", "calcsave", "read"] = "calc"
KOOPMAN_EIGEN_MODE: Literal["calc", "calcsave", "read"] = "calc"
KOOPMAN_RESPONSE_COEFFS_MODE: Literal["calc", "calcsave", "read"] = "calc"
KOOPMAN_PREDS_MODE: Literal["calc", "calcsave", "read"] = "calc"
SKILL_SCORES_MODE: Literal["calc", "calcsave", "read"] = "calc"
PLOT_MODE: Literal["save", "show", "saveshow"] | None = "show"
WHICH_PLOTS: set[Plots] = {"koopman_eigen"}
DELAY_PLOT_MODE: Literal["backward", "central"] = "backward"
KERNEL_EIGS_PLT: Sequence[int] | Literal["interactive"] | None = "interactive"
KOOPMAN_EIGS_PLT: Sequence[int] | Literal["interactive"] | None = "interactive"
LEAD_TIMES_PLT: Sequence[int] | Literal["interactive"] | None = "interactive"
INITIALIZATION_TIMES_PLT: Sequence[int] | Literal["interactive"] | None = (
    "interactive"
)

jax_env = l63.initialize_jax(
    idx_gpu=IDX_GPU,
    cache_dir=JAX_CACHE_DIR,
    xla_mem_fraction=XLA_MEM_FRACTION,
    xla_gpu_autotune_level=XLA_GPU_AUTOTUNE_LEVEL,
    fp=FP,
)
l63.initialize_matplotlib(backend=MATPLOTLIB_BACKEND)


@dataclass(frozen=True, slots=True)
class PredPars:
    """Dataclass containing prediction parameters."""

    dt: float
    """Prediction timestep."""

    num_steps: int
    """Number of timesteps for prediction."""

    which_eigs: int | tuple[int, int] | list[int]
    """Kernel eigenfunctions used in the prediction function."""

    def __str__(self) -> str:
        """Create string representation of prediction parameters."""
        match self.which_eigs:
            case int():
                eigs_str = "-".join(map(str, (0, self.which_eigs)))
            case (_, _):
                eigs_str = "-".join(map(str, self.which_eigs))
            case list():
                eigs_str = "_".join(map(str, self.which_eigs))
        return "_".join(
            (
                "pred",
                f"dt{self.dt:.2g}",
                f"nsteps{self.num_steps}",
                "neigs" + eigs_str,
            )
        )


@dataclass(frozen=True, slots=True)
class TrainPars[N: int]:
    """Dataclass containing the training parameter values."""

    data: DataPars[N]
    """Training data parameters."""

    tune: TunePars
    """Kernel tuning parameters."""

    kernel: KernelPars
    """Kernel eigendecomposition parameters."""

    koopman: KoopmanParsTransf
    """Koopman operator approximation parameters."""

    pred: PredPars
    """Prediction parameters."""

    cone: ConePars | None = None
    """Cone kernel parameters."""

    bw_tune: TunePars | None = None
    """Tuning parameters for kernel bandwidth function."""

    def __str__(self) -> str:
        """Create string representation of training parameters."""
        if self.cone is not None:
            cone_str = str(self.cone)
        else:
            cone_str = ""
        if self.bw_tune is None:
            bw_tune_str = ""
        else:
            bw_tune_str = str(self.bw_tune)
        return "_".join(
            filter(
                None,
                (
                    str(self.data),
                    str(self.tune),
                    bw_tune_str,
                    cone_str,
                    str(self.kernel),
                    str(self.koopman),
                    str(self.pred),
                ),
            )
        )

    # TODO: Complete this
    def tabulate(self, show: bool = True) -> str:
        """Create tabulated summary of the properties of a TrainPars object."""
        tables = [self.data.tabulate(name="Training data", show=show)]
        return "".join(tables)


@dataclass(frozen=True, slots=True)
class TestPars[Ntst: int]:
    """Dataclass containing test parameter values."""

    num_pred_steps: int
    """Number of prediction steps."""

    data: DataPars[Ntst]
    """Test data parameters."""

    max_batch_size: int | None = None
    """Max batch size for evalation of prediction function."""

    # TODO: Complete this
    def tabulate(self, show: bool = True) -> str:
        """Create tabulated summary of the properties of a TestPars object."""
        tables = [self.data.tabulate(name="Test data", show=show)]
        return "".join(tables)


@dataclass(frozen=True, slots=True)
class Pars[N: int, Ntst: int]:
    """Dataclass containing the parameter values used in this script."""

    train: TrainPars[N]
    """Training parameters."""

    test: TestPars[Ntst]
    """Test parameters."""

    def tabulate(self, show: bool = True) -> str:
        """Create tabulated summary of the properties of a Pars object."""
        tables = [
            self.train.tabulate(show=show),
            self.test.tabulate(show=show),
        ]
        return "".join(tables)


class CommonPars(TypedDict):
    """Helper TypedDict to check common training/test parameter values."""

    covariate: Literal["x", "y", "z", "xy", "xyz"]
    response: Literal["x", "y", "z"]
    num_half_delays: int
    velocity_covariate: bool
    velocity_fd_order: Literal[2, 4, 6, 8] | None


@dataclass(frozen=True, slots=True)
class TrainShardings:
    """Dataclass containing shardings related to the training data."""

    l2: L2FnAlgebraShardings = L2FnAlgebraShardings()
    """Shardings for the L2 space associated with the training data."""

    kernel_eigen: KernelEigenShardings = KernelEigenShardings()
    """Shardings for the kernel eigenvalue problem."""

    integral_transform: IntegralTransformShardings = (
        IntegralTransformShardings()
    )
    """Sharding of the Koopman integral transform matrix."""

    koopman_eigen: KoopmanEigenShardings = KoopmanEigenShardings()
    """Shardings for the Koopman eigenvalue problem."""


@dataclass(frozen=True, slots=True)
class TestShardings:
    """Dataclass containing shardings related to the test data."""

    l2: L2FnAlgebraShardings = L2FnAlgebraShardings()
    """Shardings for the L2 space associated with the test data."""


@dataclass(frozen=True, slots=True)
class Shardings:
    """Dataclass containing shardings used in this example."""

    train: TrainShardings = TrainShardings()
    """Training shardings."""

    test: TestShardings = TestShardings()
    """Test shardings."""


def initialize(
    experiment: Experiment,
    cone_kernel: bool,
    kernel_normalization: Literal["diffusion_maps", "bistochastic"],
    integral_transform: Literal["laplace", "gauss"],
) -> tuple[Pars[int, int], Shardings]:
    """Prepare parameters and shardings for the numerical experiment."""
    match experiment:
        case Experiment.TEST:
            fd_order = 4
            cone_pars = ConePars(zeta=0.99) if cone_kernel else None
            common_pars: CommonPars = {
                "covariate": "xyz",
                "response": "x",
                "num_half_delays": 0,
                "velocity_covariate": True if cone_pars is not None else False,
                "velocity_fd_order": fd_order
                if cone_pars is not None
                else None,
            }
            num_quad = 8192
            num_pred_steps = 50
            train_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 1.1),
                dt=0.03,
                num_spinup=10_000,
                num_samples=4096,
                num_before=0,
                num_after=num_quad,
            )
            test_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 0.9),
                dt=0.01,
                num_spinup=10_00,
                num_samples=2048,
                num_before=0,
                num_after=num_pred_steps,
            )
            bw_tune_pars = TunePars(
                manifold_dim=None,
                num_bandwidths=128,
                log10_bandwidth_lims=(-3, 3),
                bandwidth_scl=1,
            )
            if cone_pars is not None:
                tune_pars = TunePars(
                    manifold_dim=None,
                    num_bandwidths=128,
                    log10_bandwidth_lims=(-3, 3),
                    bandwidth_scl=1,
                )
            else:
                tune_pars = bw_tune_pars
            match kernel_normalization:
                case "diffusion_maps":
                    kernel_pars = DmKernelPars(
                        normalization="fokkerplanck",
                        eigensolver="eigh",
                        num_eigs=1024,
                        batch_size=32,
                    )
                case "bistochastic":
                    kernel_pars = BsKernelPars(
                        eigensolver="svd", num_eigs=512, batch_size=32
                    )
            match integral_transform:
                case "gauss":
                    koopman_pars = KoopmanParsTransf(
                        num_quad=num_quad,
                        transform="gauss",
                        quadrature="simpson",
                        tau=0.05,
                        bandwidth=4,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="exponential",
                        which_eigs_galerkin=256,
                        num_eigs=257,
                        sort_by="energy",
                        quad_batch_size=32,
                        gram_batch_size=32,
                    )
                case "laplace":
                    koopman_pars = KoopmanParsTransf(
                        num_quad=num_quad,
                        transform="laplace",
                        quadrature="simpson",
                        tau=0.5,
                        bandwidth=1,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="exponential",
                        which_eigs_galerkin=500,
                        num_eigs=257,
                        sort_by="energy",
                        quad_batch_size=32,
                        gram_batch_size=32,
                    )
            pred_pars = PredPars(
                dt=test_data_pars.dt, num_steps=num_pred_steps, which_eigs=129
            )
            shardings = Shardings()

        case Experiment.A100_EIGH:
            fd_order = 4
            cone_pars = ConePars(zeta=0.99) if cone_kernel else None
            common_pars: CommonPars = {
                "covariate": "xyz",
                "response": "x",
                "num_half_delays": 0,
                "velocity_covariate": True if cone_pars is not None else False,
                "velocity_fd_order": fd_order
                if cone_pars is not None
                else None,
            }
            num_quad = 8192
            num_pred_steps = 50
            train_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 1.1),
                dt=0.01,
                num_spinup=10_000,
                num_samples=16_384,
                num_before=0,
                num_after=num_quad,
            )
            test_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 0.9),
                dt=0.1,
                num_spinup=1000,
                num_samples=2048,
                eval_batch_size=None,
                num_before=0,
                num_after=num_pred_steps,
            )
            bw_tune_pars = TunePars(
                manifold_dim=None,
                num_bandwidths=128,
                log10_bandwidth_lims=(-3, 3),
                bandwidth_scl=1,
            )
            if cone_pars is not None:
                tune_pars = TunePars(
                    manifold_dim=None,
                    num_bandwidths=128,
                    log10_bandwidth_lims=(-3, 3),
                    bandwidth_scl=1,
                )
            else:
                tune_pars = bw_tune_pars
            match kernel_normalization:
                case "diffusion_maps":
                    kernel_pars = DmKernelPars(
                        normalization="fokkerplanck",
                        eigensolver="eigh",
                        num_eigs=1600,
                    )
                case "bistochastic":
                    kernel_pars = BsKernelPars(
                        eigensolver="svd",
                        num_eigs=1600,
                    )
            match integral_transform:
                case "gauss":
                    koopman_pars = KoopmanParsTransf(
                        transform="gauss",
                        quadrature="trapezoidal",
                        num_quad=num_quad,
                        tau=0.5,
                        bandwidth=4.7,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="exponential",
                        which_eigs_galerkin=1024,
                        num_eigs=129,
                        sort_by="energy",
                        quad_batch_size=None,
                        gram_batch_size=None,
                    )
                case "laplace":
                    koopman_pars = KoopmanParsTransf(
                        transform="laplace",
                        quadrature="trapezoidal",
                        num_quad=num_quad,
                        tau=0.5,
                        bandwidth=5,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="fejer",
                        which_eigs_galerkin=1024,
                        num_eigs=129,
                        sort_by="energy",
                        quad_batch_size=None,
                        gram_batch_size=None,
                    )
            pred_pars = PredPars(
                dt=test_data_pars.dt, num_steps=num_pred_steps, which_eigs=129
            )
            shardings = Shardings()

        case Experiment.A100_EIGSH:
            fd_order = 4
            cone_pars = ConePars(zeta=0.99) if cone_kernel else None
            common_pars: CommonPars = {
                "covariate": "xyz",
                "response": "x",
                "num_half_delays": 0,
                "velocity_covariate": True if cone_pars is not None else False,
                "velocity_fd_order": fd_order
                if cone_pars is not None
                else None,
            }
            num_quad = 8192
            num_pred_steps = 50
            train_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 1.1),
                dt=0.01,
                num_spinup=10_000,
                num_samples=65_536,
                num_before=0,
                num_after=num_quad,
            )
            test_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 0.9),
                dt=0.1,
                num_spinup=1000,
                num_samples=2048,
                eval_batch_size=None,
                num_before=0,
                num_after=num_pred_steps,
            )
            bw_tune_pars = TunePars(
                manifold_dim=None,
                num_bandwidths=128,
                log10_bandwidth_lims=(-3, 3),
                bandwidth_scl=1,
            )
            if cone_pars is not None:
                tune_pars = TunePars(
                    manifold_dim=None,
                    num_bandwidths=128,
                    log10_bandwidth_lims=(-3, 3),
                    bandwidth_scl=1,
                )
            else:
                tune_pars = bw_tune_pars
            match kernel_normalization:
                case "diffusion_maps":
                    kernel_pars = DmKernelPars(
                        normalization="fokkerplanck",
                        eigensolver="eigsh",
                        num_eigs=2048,
                    )
                case "bistochastic":
                    kernel_pars = BsKernelPars(
                        eigensolver="svds",
                        num_eigs=2048,
                    )
            match integral_transform:
                case "gauss":
                    koopman_pars = KoopmanParsTransf(
                        transform="gauss",
                        quadrature="trapezoidal",
                        num_quad=num_quad,
                        tau=0.5,
                        bandwidth=5,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="fejer",
                        which_eigs_galerkin=1024,
                        num_eigs=513,
                        sort_by="energy",
                        quad_batch_size=128,
                        gram_batch_size=512,
                    )
                case "laplace":
                    koopman_pars = KoopmanParsTransf(
                        transform="laplace",
                        quadrature="trapezoidal",
                        num_quad=num_quad,
                        tau=0.5,
                        bandwidth=5,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="fejer",
                        which_eigs_galerkin=1024,
                        num_eigs=513,
                        sort_by="energy",
                        quad_batch_size=128,
                        gram_batch_size=512,
                    )
            pred_pars = PredPars(
                dt=test_data_pars.dt, num_steps=num_pred_steps, which_eigs=513
            )
            if len(jax_env.devices) > 1:
                sharder = NamedSharder(
                    devices=jax_env.devices,
                    shape=(len(jax_env.devices),),
                    axis_names=("x"),
                )
                i_sharding = sharder.sharding("x")
                j_sharding = sharder.sharding(None, "x")
                replicating = sharder.sharding(None)
                l2_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=i_sharding
                )
                l2_tst_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=replicating
                )
                l2_quad_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=i_sharding
                )
                kernel_eigen_shardings = KernelEigenShardings(
                    eigenvalues=replicating,
                    eigenvectors=j_sharding,
                    weights=i_sharding,
                )
                integral_transform_shardings = IntegralTransformShardings(
                    quadrature=l2_quad_shardings,
                    weights=i_sharding,
                    matrix=i_sharding,
                )
                koopman_eigen_shardings = KoopmanEigenShardings(
                    eigenvalues=replicating, eigenvectors=replicating
                )
                train_shardings = TrainShardings(
                    l2=l2_shardings,
                    kernel_eigen=kernel_eigen_shardings,
                    integral_transform=integral_transform_shardings,
                    koopman_eigen=koopman_eigen_shardings,
                )
                test_shardings = TestShardings(l2=l2_tst_shardings)
            else:
                train_shardings = TrainShardings()
                test_shardings = TestShardings()
            shardings = Shardings(train=train_shardings, test=test_shardings)
        case Experiment.A100_EIGSH_4GPU:
            fd_order = 4
            cone_pars = ConePars(zeta=0.99) if cone_kernel else None
            common_pars: CommonPars = {
                "covariate": "xyz",
                "response": "x",
                "num_half_delays": 0,
                "velocity_covariate": True if cone_pars is not None else False,
                "velocity_fd_order": fd_order
                if cone_pars is not None
                else None,
            }
            num_quad = 8192
            num_pred_steps = 50
            train_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 1.1),
                dt=0.03,
                num_spinup=10_000,
                num_samples=180_000,
                # num_samples=131_072,
                num_before=0,
                num_after=num_quad,
            )
            test_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 0.9),
                dt=0.01,
                num_spinup=1000,
                num_samples=2048,
                eval_batch_size=None,
                num_before=0,
                num_after=num_pred_steps,
            )
            bw_tune_pars = TunePars(
                manifold_dim=None,
                num_bandwidths=128,
                log10_bandwidth_lims=(-3, 3),
                bandwidth_scl=1,
                bandwidth_batch_size=16,
            )
            if cone_pars is not None:
                tune_pars = TunePars(
                    manifold_dim=None,
                    num_bandwidths=128,
                    log10_bandwidth_lims=(-3, 3),
                    bandwidth_scl=1,
                )
            else:
                tune_pars = bw_tune_pars
            match kernel_normalization:
                case "diffusion_maps":
                    kernel_pars = DmKernelPars(
                        normalization="fokkerplanck",
                        eigensolver="eigsh",
                        num_eigs=2048,
                    )
                case "bistochastic":
                    kernel_pars = BsKernelPars(
                        eigensolver="svds",
                        num_eigs=2048,
                    )
            match integral_transform:
                case "gauss":
                    koopman_pars = KoopmanParsTransf(
                        transform="gauss",
                        quadrature="simpson",
                        num_quad=num_quad,
                        tau=0.05,  # 0.6
                        bandwidth=4,  # 0.75,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="exponential",
                        which_eigs_galerkin=1024,
                        num_eigs=513,
                        sort_by="energy",
                        eval_quad_batch_size=65_536,
                        quad_batch_size=125,
                        gram_batch_size=500,
                    )
                case "laplace":
                    koopman_pars = KoopmanParsTransf(
                        transform="laplace",
                        quadrature="simpson",
                        num_quad=num_quad,
                        tau=0.3,
                        bandwidth=1,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="exponential",
                        which_eigs_galerkin=1024,
                        num_eigs=513,
                        sort_by="energy",
                        eval_quad_batch_size=8192,
                        gram_batch_size=1000,
                    )
            pred_pars = PredPars(
                dt=test_data_pars.dt, num_steps=num_pred_steps, which_eigs=129
            )
            if len(jax_env.devices) > 1:
                sharder = NamedSharder(
                    devices=jax_env.devices,
                    shape=(len(jax_env.devices),),
                    axis_names=("x"),
                )
                i_sharding = sharder.sharding("x")
                j_sharding = sharder.sharding(None, "x")
                replicating = sharder.sharding(None)
                l2_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=i_sharding
                )
                l2_tst_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=replicating
                )
                l2_quad_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=replicating
                )
                kernel_eigen_shardings = KernelEigenShardings(
                    eigenvalues=replicating,
                    eigenvectors=j_sharding,
                    weights=i_sharding,
                )
                integral_transform_shardings = IntegralTransformShardings(
                    quadrature=l2_quad_shardings,
                    weights=replicating,
                    matrix=replicating,
                )
                koopman_eigen_shardings = KoopmanEigenShardings(
                    eigenvalues=replicating, eigenvectors=replicating
                )
                train_shardings = TrainShardings(
                    l2=l2_shardings,
                    kernel_eigen=kernel_eigen_shardings,
                    integral_transform=integral_transform_shardings,
                    koopman_eigen=koopman_eigen_shardings,
                )
                test_shardings = TestShardings(l2=l2_tst_shardings)
            else:
                train_shardings = TrainShardings()
                test_shardings = TestShardings()
            shardings = Shardings(train=train_shardings, test=test_shardings)
        case Experiment.H200_EIGSH:
            fd_order = 4
            cone_pars = ConePars(zeta=0.99) if cone_kernel else None
            common_pars: CommonPars = {
                "covariate": "xyz",
                "response": "x",
                "num_half_delays": 0,
                "velocity_covariate": True if cone_pars is not None else False,
                "velocity_fd_order": fd_order
                if cone_pars is not None
                else None,
            }
            num_pred_steps = 500
            num_quad = 16_384
            train_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 1.1),
                dt=0.01,
                num_spinup=10_000,
                num_samples=131_072,
                num_before=0,
                num_after=num_quad,
            )
            test_data_pars = DataPars(
                **common_pars,
                x0=(1, 1, 0.9),
                dt=0.01,
                num_spinup=10_000,
                num_samples=2048,
                num_before=0,
                num_after=num_pred_steps,
            )
            bw_tune_pars = TunePars(
                manifold_dim=None,
                num_bandwidths=128,
                log10_bandwidth_lims=(-3, 3),
                bandwidth_scl=1,
            )
            if cone_pars is not None:
                tune_pars = TunePars(
                    manifold_dim=None,
                    num_bandwidths=128,
                    log10_bandwidth_lims=(-3, 3),
                    bandwidth_scl=1,
                )
            else:
                tune_pars = bw_tune_pars
            match kernel_normalization:
                case "diffusion_maps":
                    kernel_pars = DmKernelPars(
                        normalization="fokkerplanck",
                        eigensolver="eigsh",
                        num_eigs=2048,
                    )
                case "bistochastic":
                    kernel_pars = BsKernelPars(
                        eigensolver="svds",
                        num_eigs=2048,
                    )
            match integral_transform:
                case "gauss":
                    koopman_pars = KoopmanParsTransf(
                        transform="gauss",
                        quadrature="simpson",
                        num_quad=num_quad,
                        tau=0.2,  # 0.6
                        bandwidth=4.5,  # 0.75,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="exponential",
                        which_eigs_galerkin=2000,
                        num_eigs=513,
                        sort_by="energy",
                        eval_quad_batch_size=65_536,
                        quad_batch_size=125,
                        gram_batch_size=500,
                    )
                case "laplace":
                    koopman_pars = KoopmanParsTransf(
                        transform="laplace",
                        quadrature="simpson",
                        num_quad=num_quad,
                        tau=0.3,
                        bandwidth=1,
                        dt=train_data_pars.dt,
                        laplacian_method="log",
                        smoothing_kernel="exponential",
                        which_eigs_galerkin=1024,
                        num_eigs=513,
                        sort_by="energy",
                        eval_quad_batch_size=8192,
                        gram_batch_size=1000,
                    )
            pred_pars = PredPars(
                dt=test_data_pars.dt, num_steps=num_pred_steps, which_eigs=129
            )
            shardings = Shardings()

    train_pars = TrainPars(
        data=train_data_pars,
        bw_tune=bw_tune_pars,
        cone=cone_pars,
        tune=tune_pars,
        kernel=kernel_pars,
        koopman=koopman_pars,
        pred=pred_pars,
    )
    test_pars = TestPars(data=test_data_pars, num_pred_steps=num_pred_steps)
    pars = Pars(train=train_pars, test=test_pars)
    return pars, shardings


pars, shardings = initialize(
    EXPERIMENT, CONE_KERNEL, KERNEL_NORMALIZATION, INTEGRAL_TRANSFORM
)
io = IO(root=Path.cwd() / OUTPUT_DATA_DIR)

generate_data = timeit(
    pickleit(
        l63.generate_data,
        io=io,
        mode=GENERATE_DATA_MODE,
        fname="data",
        cls=Data,
    )
)
compute_kernel_bandwidth = timeit(
    pickleit(
        knl.tune_bandwidth,
        io=io,
        mode=TUNE_KERNEL_MODE,
        fname="tune_info",
        cls=TuneInfo,
    )
)
compute_kernel_eigen = timeit(
    pickleit(
        knl.compute_eigen,
        io=io,
        mode=KERNEL_EIGEN_MODE,
        fname="kernel_eigen",
        cls=KernelEigen,
        callback=shardings.train.kernel_eigen.shard_kernel_eigen,
    )
)
compute_integral_transform_matrix = timeit(
    npyit(
        koop.compute_integral_transform_matrix,
        io=io,
        mode=INTEGRAL_TRANSFORM_MATRIX_MODE,
        fname="int_transf_mat",
        cls=Array,
        callback=partial(
            jnp.asarray,
            dtype=jax_env.real_dtype,
            device=shardings.train.integral_transform.matrix,
        ),
    )
)
compute_integral_transform_eigen_comp = timeit(
    pickleit(
        koop.compute_integral_transform_eigen_comp,
        io=io,
        mode=KOOPMAN_EIGEN_MODE,
        fname="int_transf_eigen_diff",
        cls=KoopmanEigen,
    )
)
compute_koopman_response_coeffs = timeit(
    pickleit(
        l63.compute_koopman_response_coeffs,
        io=io,
        mode=KOOPMAN_RESPONSE_COEFFS_MODE,
        fname="koopman_response_coeffs",
        cls=Array,
    )
)
compute_koopman_preds = timeit(
    pickleit(
        koop.compute_koopman_preds,
        io=io,
        mode=KOOPMAN_PREDS_MODE,
        fname="koopman_preds",
        cls=Array,
    )
)
compute_skill_scores = timeit(
    h5it(
        l63.compute_skill_scores,
        io=io,
        mode=SKILL_SCORES_MODE,
        fname="pred_scores",
        cls=SkillScores,
        callback=l63.to_skill_scores,
    )
)
plot_kernel_tuning = plotit(
    knl.plot_kernel_tuning,
    io=io,
    mode=PLOT_MODE,
    fname="bandwidth_tuning_func",
)
plot_bandwidth_function = plotit(
    l63.plot_bandwidth_function,
    io=io,
    mode=PLOT_MODE,
    fname="bandwidth_func",
)
plot_laplacian_spectrum = plotit(
    knl.plot_laplacian_spectrum, io=io, mode=PLOT_MODE, fname="lapl_spec"
)
make_kernel_evecs_plotter = plotem(
    l63.make_kernel_evecs_plotter, io=io, mode=PLOT_MODE, fname="kernel_eigen"
)
plot_integral_transform_matrix = plotit(
    koop.plot_operator_matrix, io=io, mode=PLOT_MODE, fname="int_transf_mat"
)
plot_generator_spectrum = plotit(
    koop.plot_generator_spectrum, io=io, mode=PLOT_MODE, fname="gen_spec"
)
make_koopman_evecs_plotter = plotem(
    l63.make_koopman_evecs_plotter,
    io=io,
    mode=PLOT_MODE,
    fname="koopman_eigen",
)
make_running_pred_plotter = plotem(
    l63.make_running_pred_plotter, io=io, mode=PLOT_MODE, fname="pred_running"
)
make_pred_timeseries_plotter = plotem(
    l63.make_pred_timeseries_plotter,
    io=io,
    mode=PLOT_MODE,
    fname="pred_timeseries",
)
plot_forecast_skill_scores = plotit(
    l63.plot_forecast_skill_scores, io=io, mode=PLOT_MODE, fname="pred_scores"
)


def main():
    """Perform Koopman analysis of L63 using resolvent compactification."""
    global io

    # Display information about the computation to be performed
    jax_env.tabulate()
    # TODO: This printout needs to be incorporated into tabulate()
    print(
        f"-zT = {
            -(pars.train.koopman.num_quad - 1)
            * pars.train.data.dt
            * pars.train.koopman.bandwidth: .3f}"
    )
    pars.tabulate()

    # Generate training and test data
    io @= str(pars.test.data)
    test_data = generate_data(
        pars.test.data, dtype=jax_env.real_dtype, device=jax_env.device_cpu
    )
    io @= str(pars.train.data)
    train_data = generate_data(
        pars.train.data, dtype=jax_env.real_dtype, device=jax_env.device_cpu
    )

    # Make scalar field and L2 space builders
    scl_r = scls.scalar_field(jax_env.real_dtype)
    impl_l2 = l63.make_data_driven_l2_space(
        pars=pars.train.data,
        dtype=jax_env.real_dtype,
        shardings=shardings.train.l2,
    )
    impl_l2_tst = l63.make_data_driven_l2_space(
        pars=pars.test.data,
        dtype=jax_env.real_dtype,
        shardings=shardings.test.l2,
    )

    # Set kernel shape function
    shape_func = jnp.exp

    # Create and tune bandwidth function
    if pars.train.bw_tune is not None:
        io /= str(pars.train.bw_tune)
        if pars.train.data.velocity_covariate:
            bw_sqdist = compose2(dst.sqeuclidean, (fst, fst))
        else:
            bw_sqdist = dst.sqeuclidean
        bw_tune_info = compute_kernel_bandwidth(
            pars.train.bw_tune,
            impl_l2,
            shape_func,
            bw_sqdist,
            train_data,
        )
        bandwidth_func = knl.make_data_driven_bandwidth_function(
            impl_l2, shape_func, bw_sqdist, bw_tune_info
        )
        bw_tune_info.tabulate(name="Bandwidth function tuning")

        # Plot bandwidth function tuning and bandwidth function
        if PLOT_MODE is not None and not {
            "all",
            "bandwidth_tuning",
        }.isdisjoint(WHICH_PLOTS):
            plot_kernel_tuning(bw_tune_info, title="Bandwidth function tuning")
        if PLOT_MODE is not None and not {"all", "bandwidth_func"}.isdisjoint(
            WHICH_PLOTS
        ):
            plot_bandwidth_function(
                pars.train.data,
                impl_l2,
                bandwidth_func,
                train_data,
                pars.test.data,
                impl_l2_tst,
                test_data,
                delay_plot_mode=DELAY_PLOT_MODE,
                num_plt_tst=NUM_PLT_TST,
            )
    else:
        bandwidth_func = None

    # Create and tune kernel
    if pars.train.cone is not None:
        io /= str(pars.train.cone)
        sqdist = dst.make_sqcone(
            pars.train.cone.zeta, pars.train.cone.threshold
        )
    else:
        sqdist = dst.sqeuclidean
    if bandwidth_func is not None:
        sqdist = knl.make_data_driven_scaled_sqdist(
            scl_r, sqdist, bandwidth_func
        )
    else:
        sqdist = sqdist
    io /= str(pars.train.tune)
    tune_info = compute_kernel_bandwidth(
        pars.train.tune, impl_l2, shape_func, sqdist, train_data
    )
    tune_info.tabulate(name="Kernel tuning")

    # Plot kernel tuning function
    if PLOT_MODE is not None and not {
        "all",
        "kernel_tuning",
    }.isdisjoint(WHICH_PLOTS):
        plot_kernel_tuning(tune_info, title="Kernel tuning")

    # Solve kernel eigenvalue problem
    io /= str(pars.train.kernel)
    kernel = knl.make_data_driven_rbf_kernel(
        scl_r, shape_func, sqdist, tune_info.bandwidth
    )
    kernel_eigen = compute_kernel_eigen(
        pars.train.kernel,
        impl_l2,
        kernel,
        train_data,
        tune_info.bandwidth,
        pars.train.data.num_samples,
        jax_env.real_dtype,
        shardings=shardings.train.kernel_eigen,
    )
    if len(jax_env.devices) > 1:
        kernel_eigen.inspect_array_shardings()
    kernel_eigen.tabulate(num_tabulate=NUM_TABULATE)

    # Plot spectrum of Laplacian eigenvalues
    if PLOT_MODE is not None and not {"all", "laplacian_spec"}.isdisjoint(
        WHICH_PLOTS
    ):
        plot_laplacian_spectrum(kernel_eigen)

    # Plot representative kernel eigenfunctions
    if (
        PLOT_MODE is not None
        and not {"all", "kernel_eigen"}.isdisjoint(WHICH_PLOTS)
        and KERNEL_EIGS_PLT is not None
    ):
        _, plot_kernel_eig = make_kernel_evecs_plotter(
            (pars.train.data, pars.train.kernel),
            impl_l2,
            train_data,
            kernel_eigen,
            pars.test.data,
            impl_l2_tst,
            test_data,
            kernel,
            delay_plot_mode=DELAY_PLOT_MODE,
            num_plt_tst=NUM_PLT_TST,
        )
        if KERNEL_EIGS_PLT == "interactive":
            while True:
                i = input(
                    "Select kernel eigenfunction "
                    f"0-{pars.train.kernel.num_eigs - 1} to plot, "
                    "or press Enter to continue. "
                )
                if i == "":
                    break
                else:
                    try:
                        plot_kernel_eig(int(i))
                    except ValueError:
                        print("Invalid input.")
        else:
            for i in KERNEL_EIGS_PLT:
                plot_kernel_eig(i)
                if "show" in PLOT_MODE:
                    input("Press any key to continue...")

    # Compute integral transform matrix
    io /= str(pars.train.koopman)
    impl_eval_quad = l63.make_data_driven_quadrature_evaluation_functional(
        pars.train.data,
        dtype=jax_env.real_dtype,
        num_quad=pars.train.koopman.num_quad,
        batch_size=pars.train.koopman.eval_quad_batch_size,
        shardings=shardings.train.l2,
    )
    int_transf_mat = compute_integral_transform_matrix(
        (pars.train.kernel, pars.train.koopman),
        impl_l2,
        impl_eval_quad,
        kernel,
        train_data,
        kernel_eigen,
        shardings=shardings.train.integral_transform,
    )
    if len(jax_env.devices) > 1:
        jax.debug.inspect_array_sharding(int_transf_mat, callback=print)

    # Plot integral transform matrix
    if PLOT_MODE is not None and not {"all", "integral_transf_mat"}.isdisjoint(
        WHICH_PLOTS
    ):
        match pars.train.koopman.transform:
            case "gauss":
                _title = "Gauss transform operator matrix"
            case "laplace":
                _title = "Laplace transform operator matrix"
        plot_integral_transform_matrix(int_transf_mat, title=_title)

    # Compute Koopman eigendecomposition
    c_k = vec.l2_vector_algebra(
        shape=(pars.train.koopman.dim_galerkin + 1,),
        dtype=jax_env.complex_dtype,
    )
    koopman_eigen = compute_integral_transform_eigen_comp(
        (pars.train.kernel, pars.train.koopman),
        impl_l2,
        kernel,
        train_data,
        kernel_eigen,
        int_transf_mat,
        out_shardings=shardings.train.koopman_eigen,
    )
    koopman_eigen.tabulate(num_tabulate=NUM_TABULATE)

    # Plot generator spectrum
    if PLOT_MODE is not None and not {"all", "generator_spec"}.isdisjoint(
        WHICH_PLOTS
    ):
        plot_generator_spectrum(koopman_eigen)

    # Plot representative Koopman eigenfunctions
    if (
        PLOT_MODE is not None
        and not {"all", "koopman_eigen"}.isdisjoint(WHICH_PLOTS)
        and KOOPMAN_EIGS_PLT is not None
    ):
        _, plot_koopman_eig = make_koopman_evecs_plotter(
            (pars.train.data, pars.train.kernel, pars.train.koopman),
            c_k,
            impl_l2,
            train_data,
            kernel_eigen,
            koopman_eigen,
            pars.test.data,
            impl_l2_tst,
            test_data,
            kernel,
            delay_plot_mode=DELAY_PLOT_MODE,
            num_plt_tst=NUM_PLT_TST,
        )
        if KOOPMAN_EIGS_PLT == "interactive":
            while True:
                i = input(
                    "Select Koopman eigenfunction "
                    f"0-{koopman_eigen.num_eigs - 1} to plot, "
                    "or press Enter to continue. "
                )
                if i == "":
                    break
                else:
                    try:
                        plot_koopman_eig(int(i))
                    except ValueError:
                        print("Invalid input.")
        else:
            for i in KOOPMAN_EIGS_PLT:
                plot_koopman_eig(i)

    # Compute expansion coefficients of the response function
    io /= str(pars.train.pred)
    io /= str(pars.train.data.response)
    coeffs = compute_koopman_response_coeffs(
        (pars.train.data, pars.train.kernel, pars.train.koopman),
        c_k,
        impl_l2,
        train_data,
        kernel,
        kernel_eigen,
        koopman_eigen,
        pars.train.pred.which_eigs,
    )

    # Perform time series prediction
    io /= str(pars.test.data)
    preds = compute_koopman_preds(
        (pars.train.kernel, pars.train.koopman),
        c_k,
        impl_l2,
        train_data,
        kernel,
        kernel_eigen,
        koopman_eigen,
        coeffs,
        impl_l2_tst,
        test_data,
        num_steps=pars.train.pred.num_steps,
        dt=pars.train.pred.dt,
        which_eigs=pars.train.pred.which_eigs,
    ).real

    # Plot running forecast
    if (
        PLOT_MODE is not None
        and not {"all", "running_pred"}.isdisjoint(WHICH_PLOTS)
        and LEAD_TIMES_PLT is not None
    ):
        _, plot_pred = make_running_pred_plotter(
            pars.test.data, test_data, preds
        )
        if LEAD_TIMES_PLT == "interactive":
            while True:
                i = input(
                    "Select lead time "
                    f"0-{pars.test.num_pred_steps} to plot, "
                    "or press Enter to continue. "
                )
                if i == "":
                    break
                else:
                    try:
                        plot_pred(int(i))
                    except ValueError:
                        print("Invalid input.")
        else:
            for i in LEAD_TIMES_PLT:
                plot_pred(i)

    # Plot time series forecast
    if (
        PLOT_MODE is not None
        and not {"all", "pred_timeseries"}.isdisjoint(WHICH_PLOTS)
        and INITIALIZATION_TIMES_PLT is not None
    ):
        _, plot_pred_ts = make_pred_timeseries_plotter(
            pars.test.data, test_data, preds
        )
        if INITIALIZATION_TIMES_PLT == "interactive":
            while True:
                i = input(
                    "Select initialization time "
                    f"0-{pars.test.data.num_samples} to plot, "
                    "or press Enter to continue. "
                )
                if i == "":
                    break
                else:
                    try:
                        plot_pred_ts(int(i))
                    except ValueError:
                        print("Invalid input.")
        else:
            for i in INITIALIZATION_TIMES_PLT:
                plot_pred_ts(i)

    # Compute forecast skill scores
    skill_scores = compute_skill_scores(pars.test.data, test_data, preds)
    ts = jnp.arange(pars.test.num_pred_steps + 1) * pars.test.data.dt
    print(
        tabulate(
            jnp.vstack((ts, skill_scores["nrmses"], skill_scores["accs"])).T,
            headers=["Lead time", "Normalized RMSE", "Anomaly Correlation"],
            floatfmt=".4f",
        )
    )

    # Plot forecast skill scores
    if PLOT_MODE is not None and not {"all", "skill_scores"}.isdisjoint(
        WHICH_PLOTS
    ):
        plot_forecast_skill_scores(pars.test.data, skill_scores)


if __name__ == "__main__":
    if len(sys.argv) == 2 and (sys.argv[1] == "--help" or sys.argv[1] == "-h"):
        print(__doc__)
    else:
        main()
