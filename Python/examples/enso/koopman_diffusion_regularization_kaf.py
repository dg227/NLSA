"""Koopman spectral analysis of the El Nino Southern Oscillation.

This script performs Koopman eigendecomposition to extract ENSO
eigenfunctions and then uses kernel analog forecasting to predict
the evolution of these eigenfunctions.

The training and test data used for the experiment ENSO_FROM_ERA5_IPSST
are included under /examples/enso/data.
"""

import jax.numpy as jnp
import nc_time_axis as nc_time_axis
import nlsa.jax.distance as dst
import nlsa.jax.kernels as knl
import nlsa.jax.koopman as koop
import nlsa.jax.scalars as scls
import nlsa.jax.vector_algebra as vec
import nlsa_models.climate as clim
import nlsa_models.era5 as era5
import numpy as np
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum, auto
from functools import partial
from jax import Array
from nlsa.function_algebra import compose2
from nlsa.io_actions import (
    IO,
    h5it,
    netcdfit,
    npyit,
    pickleit,
    plotit,
    plotem,
    timeit,
)
from nlsa.jax.kernels import (
    BsKernelPars,
    ConePars,
    DmKernelPars,
    KernelEigen,
    KernelEigenShardings,
    TuneInfo,
    TunePars,
)
from nlsa.jax.koopman import (
    GeneratorShardings,
    KoopmanEigen,
    KoopmanEigenShardings,
    KoopmanParsDiff,
)
from nlsa.jax.sharding import NamedSharder
from nlsa.jax.vector_algebra import L2FnAlgebraShardings
from nlsa.jax.utils import fst
from nlsa_models.climate import (
    Covariate,
    Climatology,
    DataPars,
    ModeFamilyPars,
    KoopmanPredPars,
    KoopmanKAFPredPars,
    KoopmanKAFTrainPars,
    KoopmanKAFExperimentPars,
    NPData,
    ProjectionPars,
    Response,
    SkillScores,
    TestPars,
    Time,
)
from pathlib import Path
from tabulate import tabulate
from typing import Literal, TypedDict


class Experiment(StrEnum):
    """Experiments provided in this script."""

    ELNINO_1998_FROM_ERA5_IPSST = auto()
    """Koopman analysis of the 1997-98 El Nino from ERA5 Indo-Pacific SST."""

    ELNINO_2016_FROM_ERA5_IPSST = auto()
    """Koopman analysis of the 2015-16 El Nino from ERA5 Indo-Pacific SST."""

    ELNINO_2027_FROM_ERA5_IPSST = auto()
    """Koopman analysis of the 2026-27 El Nino from ERA5 Indo-Pacific SST."""


type Plots = Literal[
    "all",
    "bandwidth_tuning",
    "bandwidth_func",
    "kernel_tuning",
    "laplacian_spec",
    "kernel_eigen",
    "kernel_modes",
    "generator_mat",
    "generator_spec",
    "koopman_eigen",
    "koopman_modes",
    "koopman_expansion_coeffs",
    "koopman_running_pred",
    "kaf_expansion_coeffs",
    "kaf_running_pred",
    "kaf_pred_timeseries",
    "kaf_skill_scores",
]

EXPERIMENT: Experiment = Experiment.ELNINO_2027_FROM_ERA5_IPSST
IDX_GPU: int | Sequence[int] | None = None  # 0
XLA_MEM_FRACTION: str | None = "0.95"
XLA_GPU_AUTOTUNE_LEVEL: Literal[0, 1, 2, 3, 4] = 4
JAX_CACHE_DIR: str | None = "jax_cache"
FP: Literal["f32", "f64"] = "f32"
CONE_KERNEL: bool = True
KERNEL_TUNING_GRAD_METHOD: Literal["explicit", "automatic"] = "explicit"
KERNEL_NORMALIZATION: Literal["diffusion_maps", "bistochastic"] = (
    "diffusion_maps"
)
MATPLOTLIB_BACKEND: Literal["Agg"] | None = None
OUTPUT_DATA_DIR = "examples/enso/data"
NUM_TABULATE = 80
EXTRACT_DATA_MODE: Literal["calc", "calcsave", "read"] = "calc"
TUNE_KERNEL_MODE: Literal["calc", "calcsave", "read"] = "calc"
KERNEL_EIGEN_MODE: Literal["calc", "calcsave", "read"] = "calc"
KERNEL_PROJECTION_MODE: Literal["calc", "calcsave", "read"] = "calc"
GENERATOR_MATRIX_MODE: Literal["calc", "calcsave", "read"] = "calc"
KOOPMAN_EIGEN_MODE: Literal["calc", "calcsave", "read"] = "calc"
KOOPMAN_EXPANSION_COEFFS_MODE: Literal["calc", "calcsave", "read"] = "calcsave"
KOOPMAN_PREDS_MODE: Literal["calc", "calcsave", "read"] = "calc"
KOOPMAN_PROJECTION_MODE: Literal["calc", "calcsave", "read"] = "calcsave"
KOOPMAN_EIG_EVAL_MODE: Literal["calc", "calcsave", "read"] = "calc"
KAF_EXPANSION_COEFFS_MODE: Literal["calc", "calcsave", "read"] = "calc"
KAF_PREDS_MODE: Literal["calc", "calcsave", "read"] = "calc"
SKILL_SCORES_MODE: Literal["calc", "calcsave", "read"] = "calc"
PLOT_MODE: Literal["save", "show", "saveshow"] | None = "show"
WHICH_PLOTS: set[Plots] = {
    "koopman_eigen",
}
DELAY_PLOT_MODE: Literal["backward", "central"] = "backward"
PLT_DATE_RANGE: tuple[str, str] | None = None
KERNEL_EIGS_PLT: Sequence[int] | Literal["interactive"] | None = "interactive"
KERNEL_MODES_PLT: Sequence[int] | Literal["interactive"] | None = "interactive"
KOOPMAN_EIGS_PLT: Sequence[int] | Literal["interactive"] | None = "interactive"
KOOPMAN_MODES_PLT: Sequence[int] | Literal["interactive"] | None = (
    "interactive"
)
LEAD_TIMES_PLT: Sequence[int] | Literal["interactive"] | None = "interactive"
INITIALIZATION_TIMES_PLT: Sequence[int] | Literal["interactive"] | None = (
    "interactive"
)


jax_env = clim.initialize_jax(
    idx_gpu=IDX_GPU,
    cache_dir=JAX_CACHE_DIR,
    xla_mem_fraction=XLA_MEM_FRACTION,
    xla_gpu_autotune_level=XLA_GPU_AUTOTUNE_LEVEL,
    fp=FP,
)
clim.initialize_matplotlib(backend=MATPLOTLIB_BACKEND)


class ModeFamily(StrEnum):
    """Families of Koopman modes used in this script."""

    SEASONAL = "Seasonal"
    TREND = "Trend"
    PDO = "PDO"
    ENSO_3YR = "3-yr ENSO"
    ENSO_EP = "EP ENSO"
    ENSO_CP = "CP ENSO"
    ENSO_ALL = auto()
    AMO = "AMO?"
    DECADAL1 = "Decadal 1"
    DECADAL2 = "Decadal 2"
    DECADAL3 = "Decadal 3"
    INTERANNUAL1 = "Interannual 1"
    INTERANNUAL2 = "Interannual 2"
    INTERANNUAL3 = "Interannual 3"


class CommonPars(TypedDict):
    """Helper TypedDict to check common training/test parameter values."""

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

    generator: GeneratorShardings = GeneratorShardings()
    """Sharding of the Koopman generator matrix."""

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


def from_experiment(
    experiment: Experiment,
    cone_kernel: bool,
    kernel_normalization: Literal["diffusion_maps", "bistochastic"],
) -> tuple[
    KoopmanKAFExperimentPars[Literal["monthly"], KoopmanParsDiff],
    Shardings,
]:
    """Prepare parameters and shardings for the numerical experiment."""
    koopman_mode_family_pars: dict[str, ModeFamilyPars] | None = None
    match experiment:
        case Experiment.ELNINO_1998_FROM_ERA5_IPSST:
            cone_pars = ConePars(zeta=0.99) if cone_kernel else None
            era5_io = era5.IO(
                input_path="/storage/data/era5/monthly_1940-202608_nc",
                file_format="nc",
            )
            era5_io_proj = era5.IO(
                input_path="/storage/data/era5/monthly_1940-202609",
                file_format="nc",
            )
            time_sampling = "monthly"
            fd_order = 4
            num_half_delays = 24
            num_pred_steps = 24
            train_date_range = ("1940-01-01", "1997-05-01")
            test_date_range = ("1990-01-01", "2026-08-31")
            common_pars: CommonPars = {
                "num_half_delays": num_half_delays,
                "velocity_covariate": True if cone_pars is not None else False,
                "velocity_fd_order": fd_order
                if cone_pars is not None
                else None,
            }
            climatology_date_range = train_date_range
            covariate_rolling_window = None
            covariate_rolling_mode = "center"
            train_covariate_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=covariate_rolling_window,
                rolling_mode=covariate_rolling_mode,
            )
            test_covariate_time = Time(
                date_range=test_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=covariate_rolling_window,
                rolling_mode=covariate_rolling_mode,
            )
            covariate_climatology = Climatology(remove=False, standardize=True)
            covariate_vars = [era5.Var.SST]
            covariate_domain = era5.indo_pacific_domain(step_lon=8, step_lat=8)
            projection_rolling_window = None
            projection_rolling_mode = "center"
            projection_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=projection_rolling_window,
                rolling_mode=projection_rolling_mode,
            )
            projection_climatology = Climatology(
                remove=False, standardize=False
            )
            projection_vars = [era5.Var.Z]
            projection_domain = era5.global_domain(step_lon=2, step_lat=2)
            response_rolling_window = None
            response_rolling_mode = "center"
            train_response_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                rolling_window=response_rolling_window,
                rolling_mode=response_rolling_mode,
                custom_climatology_date_range=climatology_date_range,
            )
            test_response_time = Time(
                date_range=test_date_range,
                sampling=time_sampling,
                rolling_window=response_rolling_window,
                rolling_mode=response_rolling_mode,
                custom_climatology_date_range=climatology_date_range,
            )
            response_climatology = Climatology(remove=True, standardize=False)
            response_var = era5.Var.SST
            response_domain = era5.nino34_domain(sampling="area_averaged")
            train_covariate_specs = (
                era5.DataSpecs(
                    vars=covariate_vars,
                    domain=covariate_domain,
                    time=train_covariate_time,
                    io=era5_io,
                    climatology=covariate_climatology,
                ),
            )
            projection_specs = era5.DataSpecs(
                vars=projection_vars,
                domain=projection_domain,
                time=projection_time,
                io=era5_io_proj,
                climatology=projection_climatology,
            )
            train_response_specs = era5.DataSpecs(
                vars=[response_var],
                domain=response_domain,
                time=train_response_time,
                io=era5_io,
                climatology=response_climatology,
            )
            test_covariate_specs = (
                era5.DataSpecs(
                    vars=covariate_vars,
                    domain=covariate_domain,
                    time=test_covariate_time,
                    io=era5_io,
                    climatology=covariate_climatology,
                ),
            )
            test_response_specs = era5.DataSpecs(
                vars=[response_var],
                domain=response_domain,
                time=test_response_time,
                io=era5_io,
                climatology=response_climatology,
            )
            train_data_pars = DataPars(
                covariate=Covariate(specs=train_covariate_specs),
                response=Response(specs=train_response_specs),
                num_before=fd_order // 2,
                num_after=max(fd_order // 2, num_pred_steps),
                eval_batch_size=None,
                **common_pars,
            )
            test_data_pars = DataPars(
                covariate=Covariate(specs=test_covariate_specs),
                response=Response(specs=test_response_specs),
                **common_pars,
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
                    bandwidth_scl=2,
                )
            else:
                tune_pars = TunePars(
                    manifold_dim=None,
                    num_bandwidths=128,
                    log10_bandwidth_lims=(-3, 3),
                    bandwidth_scl=2,
                )
            match kernel_normalization:
                case "diffusion_maps":
                    kernel_pars = DmKernelPars(
                        normalization="fokkerplanck",
                        eigensolver="eigh",
                        num_eigs=512,
                    )
                case "bistochastic":
                    kernel_pars = BsKernelPars(
                        eigensolver="svd",
                        num_eigs=512,
                    )
            koopman_pars = KoopmanParsDiff(
                fd_order=fd_order,
                dt=1,
                antisym=False,
                tau=0.005,
                laplacian_method="inv",
                which_eigs_galerkin=400,
                num_eigs=65,
                sort_by="energy",
                gram_batch_size=None,
                eval_tx_batch_size=None,
            )
            koopman_kaf_pred_pars = KoopmanKAFPredPars(
                which_kernel_eigs=256,
                idx_koopman_eig=8,
                num_steps=num_pred_steps,
            )
            kernel_projection_pars = None
            koopman_projection_pars = ProjectionPars(
                data=projection_specs,
                time_origin=train_data_pars.delay_embedding_end,
                which_pcs=slice(0, 64),
                lead_steps=0,
            )
            koopman_mode_family_pars = {
                "enso_all": ModeFamilyPars(
                    name="ENSO",
                    idx=[8, 9, 28, 32],
                    delay_embedding_alignment="end",
                )
            }
            koopman_pred_pars = KoopmanPredPars(
                dt=1, num_steps=num_pred_steps, which_eigs=[8, 9]
            )
            if len(jax_env.devices) > 1:
                sharder = NamedSharder(
                    devices=jax_env.devices,
                    shape=(len(jax_env.devices),),
                    axis_names=("x"),
                )
                x_sharding = sharder.sharding("x")
                replicating = sharder.sharding(None)
                l2_shardings = L2FnAlgebraShardings(
                    data=x_sharding, vectors=x_sharding
                )
                l2_tst_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=replicating
                )
                l2_quad_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=x_sharding
                )
                kernel_eigen_shardings = KernelEigenShardings(
                    eigenvalues=replicating,
                    eigenvectors=x_sharding,
                    weights=x_sharding,
                )
                gen_shardings = GeneratorShardings(
                    tangents=l2_quad_shardings,
                    matrix=x_sharding,
                )
                koopman_eigen_shardings = KoopmanEigenShardings(
                    eigenvalues=replicating,
                    eigenvectors=replicating,
                )
                train_shardings = TrainShardings(
                    l2=l2_shardings,
                    kernel_eigen=kernel_eigen_shardings,
                    generator=gen_shardings,
                    koopman_eigen=koopman_eigen_shardings,
                )
                test_shardings = TestShardings(l2=l2_tst_shardings)
            else:
                train_shardings = TrainShardings()
                test_shardings = TestShardings()
            shardings = Shardings(train=train_shardings, test=test_shardings)
        case Experiment.ELNINO_2016_FROM_ERA5_IPSST:
            cone_pars = ConePars(zeta=0.99) if cone_kernel else None
            era5_io = era5.IO(
                input_path="/storage/data/era5/monthly_1940-202608_nc",
                file_format="nc",
            )
            time_sampling = "monthly"
            fd_order = 4
            num_half_delays = 24
            num_pred_steps = 24
            train_date_range = ("1940-01-01", "2015-07-01")
            test_date_range = ("1990-01-01", "2026-08-31")
            common_pars: CommonPars = {
                "num_half_delays": num_half_delays,
                "velocity_covariate": True if cone_pars is not None else False,
                "velocity_fd_order": fd_order
                if cone_pars is not None
                else None,
            }
            climatology_date_range = train_date_range
            covariate_rolling_window = None
            covariate_rolling_mode = "center"
            train_covariate_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=covariate_rolling_window,
                rolling_mode=covariate_rolling_mode,
            )
            test_covariate_time = Time(
                date_range=test_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=covariate_rolling_window,
                rolling_mode=covariate_rolling_mode,
            )
            covariate_climatology = Climatology(remove=False, standardize=True)
            covariate_vars = [era5.Var.SST]
            covariate_domain = era5.indo_pacific_domain(step_lon=8, step_lat=8)
            projection_rolling_window = None
            projection_rolling_mode = "center"
            projection_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=projection_rolling_window,
                rolling_mode=projection_rolling_mode,
            )
            projection_climatology = Climatology(
                remove=False, standardize=False
            )
            projection_vars = [era5.Var.SST]
            projection_domain = era5.global_domain(step_lon=4, step_lat=4)
            response_rolling_window = None
            response_rolling_mode = "center"
            train_response_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                rolling_window=response_rolling_window,
                rolling_mode=response_rolling_mode,
                custom_climatology_date_range=climatology_date_range,
            )
            test_response_time = Time(
                date_range=test_date_range,
                sampling=time_sampling,
                rolling_window=response_rolling_window,
                rolling_mode=response_rolling_mode,
                custom_climatology_date_range=climatology_date_range,
            )
            response_climatology = Climatology(remove=True, standardize=False)
            response_var = era5.Var.SST
            response_domain = era5.nino34_domain(sampling="area_averaged")
            train_covariate_specs = (
                era5.DataSpecs(
                    vars=covariate_vars,
                    domain=covariate_domain,
                    time=train_covariate_time,
                    io=era5_io,
                    climatology=covariate_climatology,
                ),
            )
            projection_specs = era5.DataSpecs(
                vars=projection_vars,
                domain=projection_domain,
                time=projection_time,
                io=era5_io,
                climatology=projection_climatology,
            )
            train_response_specs = era5.DataSpecs(
                vars=[response_var],
                domain=response_domain,
                time=train_response_time,
                io=era5_io,
                climatology=response_climatology,
            )
            test_covariate_specs = (
                era5.DataSpecs(
                    vars=covariate_vars,
                    domain=covariate_domain,
                    time=test_covariate_time,
                    io=era5_io,
                    climatology=covariate_climatology,
                ),
            )
            test_response_specs = era5.DataSpecs(
                vars=[response_var],
                domain=response_domain,
                time=test_response_time,
                io=era5_io,
                climatology=response_climatology,
            )
            train_data_pars = DataPars(
                covariate=Covariate(specs=train_covariate_specs),
                response=Response(specs=train_response_specs),
                num_before=fd_order // 2,
                num_after=max(fd_order // 2, num_pred_steps),
                eval_batch_size=None,
                **common_pars,
            )
            test_data_pars = DataPars(
                covariate=Covariate(specs=test_covariate_specs),
                response=Response(specs=test_response_specs),
                **common_pars,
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
                    bandwidth_scl=2,
                )
            else:
                tune_pars = TunePars(
                    manifold_dim=None,
                    num_bandwidths=128,
                    log10_bandwidth_lims=(-3, 3),
                    bandwidth_scl=2,
                )
            match kernel_normalization:
                case "diffusion_maps":
                    kernel_pars = DmKernelPars(
                        normalization="fokkerplanck",
                        eigensolver="eigh",
                        num_eigs=800,
                    )
                case "bistochastic":
                    kernel_pars = BsKernelPars(
                        eigensolver="svd",
                        num_eigs=512,
                    )
            koopman_pars = KoopmanParsDiff(
                fd_order=fd_order,
                dt=1,
                antisym=False,
                tau=0.002,
                laplacian_method="inv",
                which_eigs_galerkin=400,
                num_eigs=129,
                sort_by="energy",
                gram_batch_size=None,
                eval_tx_batch_size=None,
            )
            koopman_mode_family_pars = {
                "enso_all": ModeFamilyPars(
                    name="ENSO",
                    idx=[15, 16],
                    delay_embedding_alignment="end",
                )
            }
            koopman_pred_pars = KoopmanPredPars(
                dt=1, num_steps=num_pred_steps, which_eigs=[15, 16]
            )
            koopman_kaf_pred_pars = KoopmanKAFPredPars(
                which_kernel_eigs=400,
                idx_koopman_eig=64,
                num_steps=num_pred_steps,
            )
            kernel_projection_pars = None
            koopman_projection_pars = ProjectionPars(
                data=projection_specs,
                time_origin=train_data_pars.delay_embedding_center,
                which_pcs=slice(0, 65),
                lead_steps=0,
            )
            if len(jax_env.devices) > 1:
                sharder = NamedSharder(
                    devices=jax_env.devices,
                    shape=(len(jax_env.devices),),
                    axis_names=("x"),
                )
                x_sharding = sharder.sharding("x")
                replicating = sharder.sharding(None)
                l2_shardings = L2FnAlgebraShardings(
                    data=x_sharding, vectors=x_sharding
                )
                l2_tst_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=replicating
                )
                l2_quad_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=x_sharding
                )
                kernel_eigen_shardings = KernelEigenShardings(
                    eigenvalues=replicating,
                    eigenvectors=x_sharding,
                    weights=x_sharding,
                )
                gen_shardings = GeneratorShardings(
                    tangents=l2_quad_shardings,
                    matrix=x_sharding,
                )
                koopman_eigen_shardings = KoopmanEigenShardings(
                    eigenvalues=replicating,
                    eigenvectors=replicating,
                )
                train_shardings = TrainShardings(
                    l2=l2_shardings,
                    kernel_eigen=kernel_eigen_shardings,
                    generator=gen_shardings,
                    koopman_eigen=koopman_eigen_shardings,
                )
                test_shardings = TestShardings(l2=l2_tst_shardings)
            else:
                train_shardings = TrainShardings()
                test_shardings = TestShardings()
            shardings = Shardings(train=train_shardings, test=test_shardings)
        case Experiment.ELNINO_2027_FROM_ERA5_IPSST:
            cone_pars = ConePars(zeta=0.99) if cone_kernel else None
            era5_io = era5.IO(
                input_path="/storage/data/era5/monthly_1940-202608_nc",
                file_format="nc",
            )
            era5_io_proj = era5.IO(
                input_path="/storage/data/era5/monthly_1940-202609",
                file_format="nc",
            )
            time_sampling = "monthly"
            fd_order = 4
            num_half_delays = 24
            num_pred_steps = 24
            train_date_range = ("1940-01-01", "2026-08-01")
            test_date_range = ("1990-01-01", "2026-08-31")
            common_pars: CommonPars = {
                "num_half_delays": num_half_delays,
                "velocity_covariate": True if cone_pars is not None else False,
                "velocity_fd_order": fd_order
                if cone_pars is not None
                else None,
            }
            climatology_date_range = train_date_range
            covariate_rolling_window = None
            covariate_rolling_mode = "center"
            train_covariate_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=covariate_rolling_window,
                rolling_mode=covariate_rolling_mode,
            )
            test_covariate_time = Time(
                date_range=test_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=covariate_rolling_window,
                rolling_mode=covariate_rolling_mode,
            )
            covariate_climatology = Climatology(remove=False, standardize=True)
            covariate_vars = [era5.Var.SST]
            covariate_domain = era5.indo_pacific_domain(step_lon=8, step_lat=8)
            projection_rolling_window = None
            projection_rolling_mode = "center"
            projection_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                custom_climatology_date_range=climatology_date_range,
                rolling_window=projection_rolling_window,
                rolling_mode=projection_rolling_mode,
            )
            projection_climatology = Climatology(
                remove=False, standardize=False
            )
            projection_vars = [
                era5.Var.SST,
                era5.Var.U10,
                era5.Var.Z,
                era5.Var.TP,
            ]
            projection_domain = era5.global_domain(step_lon=2, step_lat=2)
            response_rolling_window = None
            response_rolling_mode = "center"
            train_response_time = Time(
                date_range=train_date_range,
                sampling=time_sampling,
                rolling_window=response_rolling_window,
                rolling_mode=response_rolling_mode,
                custom_climatology_date_range=climatology_date_range,
            )
            test_response_time = Time(
                date_range=test_date_range,
                sampling=time_sampling,
                rolling_window=response_rolling_window,
                rolling_mode=response_rolling_mode,
                custom_climatology_date_range=climatology_date_range,
            )
            response_climatology = Climatology(remove=True, standardize=False)
            response_var = era5.Var.SST
            response_domain = era5.nino34_domain(sampling="area_averaged")
            train_covariate_specs = (
                era5.DataSpecs(
                    vars=covariate_vars,
                    domain=covariate_domain,
                    time=train_covariate_time,
                    io=era5_io,
                    climatology=covariate_climatology,
                ),
            )
            projection_specs = era5.DataSpecs(
                vars=projection_vars,
                domain=projection_domain,
                time=projection_time,
                io=era5_io_proj,
                climatology=projection_climatology,
            )
            train_response_specs = era5.DataSpecs(
                vars=[response_var],
                domain=response_domain,
                time=train_response_time,
                io=era5_io,
                climatology=response_climatology,
            )
            test_covariate_specs = (
                era5.DataSpecs(
                    vars=covariate_vars,
                    domain=covariate_domain,
                    time=test_covariate_time,
                    io=era5_io,
                    climatology=covariate_climatology,
                ),
            )
            test_response_specs = era5.DataSpecs(
                vars=[response_var],
                domain=response_domain,
                time=test_response_time,
                io=era5_io,
                climatology=response_climatology,
            )
            train_data_pars = DataPars(
                covariate=Covariate(specs=train_covariate_specs),
                response=Response(specs=train_response_specs),
                num_before=fd_order // 2,
                num_after=max(fd_order // 2, num_pred_steps),
                eval_batch_size=None,
                **common_pars,
            )
            test_data_pars = DataPars(
                covariate=Covariate(specs=test_covariate_specs),
                response=Response(specs=test_response_specs),
                **common_pars,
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
                    bandwidth_scl=2,
                )
            else:
                tune_pars = TunePars(
                    manifold_dim=None,
                    num_bandwidths=128,
                    log10_bandwidth_lims=(-3, 3),
                    bandwidth_scl=2,
                )
            match kernel_normalization:
                case "diffusion_maps":
                    kernel_pars = DmKernelPars(
                        normalization="fokkerplanck",
                        eigensolver="eigh",
                        num_eigs=800,
                    )
                case "bistochastic":
                    kernel_pars = BsKernelPars(
                        eigensolver="svd",
                        num_eigs=512,
                    )
            kernel_projection_pars = None
            koopman_pars = KoopmanParsDiff(
                fd_order=fd_order,
                dt=1,
                antisym=False,
                tau=0.005,
                laplacian_method="inv",
                which_eigs_galerkin=400,
                num_eigs=129,
                sort_by="energy",
                gram_batch_size=None,
                eval_tx_batch_size=None,
            )
            koopman_projection_pars = ProjectionPars(
                data=projection_specs,
                time_origin=train_data_pars.delay_embedding_end,
                which_pcs=slice(0, 65),
                lead_steps=0,
            )
            koopman_mode_family_pars = {
                ModeFamily.SEASONAL: ModeFamilyPars(
                    name=ModeFamily.SEASONAL,
                    idx=[1, 2, 3, 4, 5, 6],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.TREND: ModeFamilyPars(
                    name=ModeFamily.TREND,
                    idx=[7, 8, 9, 12, 13, 57, 58],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.ENSO_EP: ModeFamilyPars(
                    name=ModeFamily.ENSO_EP,
                    idx=[10, 11, 14, 15, 17, 18, 21, 22, 32, 33],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.PDO: ModeFamilyPars(
                    name=ModeFamily.PDO,
                    idx=[16, 19, 20, 37, 38],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.AMO: ModeFamilyPars(
                    name=ModeFamily.AMO,
                    idx=[23, 24, 29, 30, 34, 35],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.ENSO_3YR: ModeFamilyPars(
                    name=ModeFamily.ENSO_3YR,
                    idx=[25, 26, 27, 28, 45, 46],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.DECADAL1: ModeFamilyPars(
                    name=ModeFamily.DECADAL1,
                    idx=[31, 43, 44],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.DECADAL2: ModeFamilyPars(
                    name=ModeFamily.DECADAL2,
                    idx=[36, 49, 50],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.ENSO_CP: ModeFamilyPars(
                    name=ModeFamily.ENSO_CP,
                    idx=[39, 40, 47, 48],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.DECADAL3: ModeFamilyPars(
                    name=ModeFamily.DECADAL3,
                    idx=[41, 42, 53, 54, 59, 60],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.INTERANNUAL1: ModeFamilyPars(
                    name=ModeFamily.INTERANNUAL1,
                    idx=[51, 52],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.INTERANNUAL2: ModeFamilyPars(
                    name=ModeFamily.INTERANNUAL2,
                    idx=[55, 56],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.INTERANNUAL3: ModeFamilyPars(
                    name=ModeFamily.INTERANNUAL3,
                    idx=[61, 62],
                    delay_embedding_alignment="end",
                ),
                ModeFamily.ENSO_ALL: ModeFamilyPars(
                    name=ModeFamily.ENSO_ALL,
                    idx=[10, 11, 25, 26, 39, 40],
                    delay_embedding_alignment="end",
                ),
            }
            koopman_pred_pars = KoopmanPredPars(
                dt=1, num_steps=num_pred_steps, which_eigs=63
            )
            koopman_kaf_pred_pars = KoopmanKAFPredPars(
                which_kernel_eigs=400,
                idx_koopman_eig=koopman_mode_family_pars["enso_all"].idx[0],
                num_steps=num_pred_steps,
            )
            if len(jax_env.devices) > 1:
                sharder = NamedSharder(
                    devices=jax_env.devices,
                    shape=(len(jax_env.devices),),
                    axis_names=("x"),
                )
                x_sharding = sharder.sharding("x")
                replicating = sharder.sharding(None)
                l2_shardings = L2FnAlgebraShardings(
                    data=x_sharding, vectors=x_sharding
                )
                l2_tst_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=replicating
                )
                l2_quad_shardings = L2FnAlgebraShardings(
                    data=replicating, vectors=x_sharding
                )
                kernel_eigen_shardings = KernelEigenShardings(
                    eigenvalues=replicating,
                    eigenvectors=x_sharding,
                    weights=x_sharding,
                )
                gen_shardings = GeneratorShardings(
                    tangents=l2_quad_shardings,
                    matrix=x_sharding,
                )
                koopman_eigen_shardings = KoopmanEigenShardings(
                    eigenvalues=replicating,
                    eigenvectors=replicating,
                )
                train_shardings = TrainShardings(
                    l2=l2_shardings,
                    kernel_eigen=kernel_eigen_shardings,
                    generator=gen_shardings,
                    koopman_eigen=koopman_eigen_shardings,
                )
                test_shardings = TestShardings(l2=l2_tst_shardings)
            else:
                train_shardings = TrainShardings()
                test_shardings = TestShardings()
            shardings = Shardings(train=train_shardings, test=test_shardings)

    train_pars = KoopmanKAFTrainPars(
        data=train_data_pars,
        bw_tune=bw_tune_pars,
        cone=cone_pars,
        tune=tune_pars,
        kernel=kernel_pars,
        koopman=koopman_pars,
        koopman_pred=koopman_pred_pars,
        koopman_kaf_pred=koopman_kaf_pred_pars,
    )
    test_pars = TestPars(
        data=test_data_pars, num_pred_steps=koopman_kaf_pred_pars.num_steps
    )
    pars = KoopmanKAFExperimentPars(
        train=train_pars,
        test=test_pars,
        kernel_projection=kernel_projection_pars,
        koopman_projection=koopman_projection_pars,
        koopman_mode_family=koopman_mode_family_pars,
    )
    return pars, shardings


pars, shardings = from_experiment(
    EXPERIMENT, CONE_KERNEL, KERNEL_NORMALIZATION
)
io = IO(root=Path.cwd() / OUTPUT_DATA_DIR)


extract_data_arrays = timeit(
    pickleit(
        clim.extract_data_arrays,
        io=io,
        mode=EXTRACT_DATA_MODE,
        fname="data",
        cls=NPData,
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
compute_kernel_eigen_projections = timeit(
    netcdfit(
        clim.compute_eigenfunction_projections,
        io=io,
        mode=KERNEL_PROJECTION_MODE,
        fname="kernel_eigen_proj",
    )
)
compute_generator_matrix = timeit(
    npyit(
        koop.compute_generator_matrix,
        io=io,
        mode=GENERATOR_MATRIX_MODE,
        fname="gen_mat",
        cls=Array,
        callback=partial(
            jnp.asarray,
            dtype=jax_env.real_dtype,
            device=shardings.train.generator.matrix,
        ),
    )
)
compute_diffusion_regularized_generator_eigen = timeit(
    pickleit(
        koop.compute_diffusion_regularized_generator_eigen,
        io=io,
        mode=KOOPMAN_EIGEN_MODE,
        fname="generator_eigen_diff",
        cls=KoopmanEigen,
    )
)
evaluate_koopman_eigenfunction = timeit(
    pickleit(
        koop.evaluate_eigenfunction,
        io=io,
        mode=KOOPMAN_EIG_EVAL_MODE,
        fname="koop_eig",
        cls=Array,
    )
)
compute_koopman_expansion_coeffs = timeit(
    pickleit(
        clim.compute_koopman_expansion_coeffs,
        io=io,
        mode=KOOPMAN_EXPANSION_COEFFS_MODE,
        fname="koopman_expansion_coeffs",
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
compute_koopman_eigen_projections = timeit(
    netcdfit(
        clim.compute_eigenfunction_projections,
        io=io,
        mode=KOOPMAN_PROJECTION_MODE,
        fname="koopman_eigen_proj",
    )
)
compute_kaf_expansion_coeffs = timeit(
    pickleit(
        clim.compute_kaf_expansion_coeffs,
        io=io,
        mode=KAF_EXPANSION_COEFFS_MODE,
        fname="kaf_coeffs",
        cls=Array,
    )
)
compute_kaf_preds = timeit(
    pickleit(
        knl.compute_kaf_preds,
        io=io,
        mode=KAF_PREDS_MODE,
        fname="kaf_preds",
        cls=Array,
    )
)
compute_skill_scores = timeit(
    h5it(
        clim.compute_skill_scores,
        io=io,
        mode=SKILL_SCORES_MODE,
        fname="pred_scores",
        cls=SkillScores,
        callback=clim.to_skill_scores,
    )
)
plot_kernel_tuning = plotit(
    knl.plot_kernel_tuning,
    io=io,
    mode=PLOT_MODE,
    fname="bandwidth_tuning_func",
)
plot_bandwidth_function = plotit(
    clim.plot_bandwidth_function,
    io=io,
    mode=PLOT_MODE,
    fname="bandwidth_func",
)
plot_laplace_spectrum = plotit(
    knl.plot_laplacian_spectrum, io=io, mode=PLOT_MODE, fname="lapl_spec"
)
make_kernel_evecs_plotter = plotem(
    clim.make_kernel_evecs_plotter,
    io=io,
    mode=PLOT_MODE,
    fname="kernel_eigen",
)
make_kernel_mode_plotter = plotem(
    clim.make_2d_mode_plotter_with_leads,
    io=io,
    mode=PLOT_MODE,
    fname="kernel_modes",
)
plot_generator_matrix = plotit(
    koop.plot_operator_matrix, io=io, mode=PLOT_MODE, fname="gen_mat"
)
plot_generator_spectrum = plotit(
    koop.plot_generator_spectrum, io=io, mode=PLOT_MODE, fname="gen_spec"
)
make_koopman_evecs_plotter = plotem(
    clim.make_koopman_evecs_plotter,
    io=io,
    mode=PLOT_MODE,
    fname="koopman_eigen",
    fmt="pdf",
)
make_koopman_mode_plotter = plotem(
    clim.make_2d_mode_plotter_with_leads,
    io=io,
    mode=PLOT_MODE,
    fname="koopman_modes",
)
plot_koopman_expansion_coeffs = plotit(
    koop.plot_koopman_expansion_coeffs,
    io=io,
    mode=PLOT_MODE,
    fname="koopman_expansion_coeffs",
)
make_koopman_running_pred_plotter = plotem(
    clim.make_running_pred_plotter,
    io=io,
    mode=PLOT_MODE,
    fname="koopman_pred_running",
)
plot_kaf_expansion_coeffs = plotit(
    knl.plot_kaf_expansion_coeffs,
    io=io,
    mode=PLOT_MODE,
    fname="kaf_expansion_coeffs",
)
make_kaf_running_pred_plotter = plotem(
    clim.make_running_pred_plotter,
    io=io,
    mode=PLOT_MODE,
    fname="kaf_pred_running",
)
make_kaf_pred_timeseries_plotter = plotem(
    clim.make_pred_timeseries_plotter,
    io=io,
    mode=PLOT_MODE,
    fname="kaf_pred_timeseries",
)
plot_forecast_skill_scores = plotit(
    clim.plot_forecast_skill_scores,
    io=io,
    mode=PLOT_MODE,
    fname="pred_scores",
)


def main():
    """Koopman analysis and kernel analog forecasting of ENSO."""
    global io

    # Display information about the computation to be performed
    jax_env.tabulate()
    pars.tabulate()

    # Generate training and test data
    io @= str(pars.train.data.covariate)
    io /= str(pars.train.data.response)
    io /= str(pars.train.data)
    train_data = extract_data_arrays(
        pars.train.data,
        dtype=np.dtype(np.float64),
    ).to_device(dtype=jax_env.real_dtype, shardings=shardings.train.l2.data)
    io @= str(pars.test.data.covariate)
    io /= str(pars.test.data.response)
    io /= str(pars.test.data)
    test_data = extract_data_arrays(
        pars.test.data, dtype=np.dtype(np.float64)
    ).to_device(dtype=jax_env.real_dtype, shardings=shardings.test.l2.data)

    # Make scalar field and L2 space builders
    scl_r = scls.scalar_field(jax_env.real_dtype)
    impl_l2 = clim.make_data_driven_l2_space(
        data_pars=pars.train.data,
        dtype=jax_env.real_dtype,
        shardings=shardings.train.l2,
    )
    impl_l2_tst = clim.make_data_driven_l2_space(
        data_pars=pars.test.data,
        dtype=jax_env.real_dtype,
        shardings=shardings.test.l2,
    )

    # Set kernel shape function
    io @= str(pars.train.data.covariate)
    io /= str(pars.train.data)
    shape_func = jnp.exp
    match KERNEL_TUNING_GRAD_METHOD:
        case "explicit":
            neg_grad_shape_func = jnp.exp
        case "automatic":
            neg_grad_shape_func = None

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
            neg_grad_shape_func,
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
                shardings.train.l2.data,
                pars.test.data,
                impl_l2_tst,
                test_data,
                shardings.test.l2.data,
                delay_plot_mode=DELAY_PLOT_MODE,
                plt_date_range=PLT_DATE_RANGE,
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
        pars.train.tune,
        impl_l2,
        shape_func,
        sqdist,
        train_data,
        neg_grad_shape_func,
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
        plot_laplace_spectrum(kernel_eigen)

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
            shardings.train.l2.data,
            pars.test.data,
            impl_l2_tst,
            test_data,
            shardings.test.l2.data,
            kernel,
            delay_plot_mode=DELAY_PLOT_MODE,
            plt_date_range=PLT_DATE_RANGE,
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

    # Compute projections onto kernel eigenfunctions
    if pars.kernel_projection is not None:
        io /= str(pars.kernel_projection.data)
        io /= str(pars.kernel_projection)
        ds_kernel_proj = compute_kernel_eigen_projections(
            pars.kernel_projection,
            kernel_eigen.dual_evecs,
            weights=1 / pars.train.data.num_delay_samples,
        )

        # Plot representative kernel modes
        if (
            PLOT_MODE is not None
            and not {"all", "kernel_modes"}.isdisjoint(WHICH_PLOTS)
            and KERNEL_MODES_PLT is not None
        ):
            _, plot_kernel_mode = make_kernel_mode_plotter(
                ds_kernel_proj,
                vars=pars.kernel_projection.data.varnames,
                # ocean_only_vars=pars.kernel_projection.data.varnames[0],
            )
            if KERNEL_MODES_PLT == "interactive":
                while True:
                    i = input(
                        "Select kernel mode "
                        f"0-{ds_kernel_proj.sizes['mode'] - 1} to plot, "
                        "or press Enter to continue. "
                    )
                    if i == "":
                        break
                    else:
                        try:
                            plot_kernel_mode(int(i))
                        except ValueError:
                            print("Invalid input.")
            else:
                for i in KERNEL_MODES_PLT:
                    plot_kernel_mode(i)
                    if "show" in PLOT_MODE:
                        input("Press any key to continue...")

        io -= 2

    # Compute generator matrix
    io /= str(pars.train.koopman)
    impl_eval_tx = clim.make_data_driven_tangent_evaluation_functional_fd(
        data_pars=pars.train.data,
        dtype=jax_env.real_dtype,
        fd_order=pars.train.koopman.fd_order,
        shardings=shardings.train.l2,
    )
    gen_mat = compute_generator_matrix(
        (pars.train.kernel, pars.train.koopman),
        impl_l2,
        impl_eval_tx,
        kernel,
        train_data,
        kernel_eigen,
        shardings=shardings.train.generator,
    )

    # Plot generator matrix
    if PLOT_MODE is not None and not {"all", "generator_mat"}.isdisjoint(
        WHICH_PLOTS
    ):
        plot_generator_matrix(gen_mat, title="Generator matrix")

    # Compute Koopman eigendecomposition
    c_k = vec.l2_vector_algebra(
        shape=(pars.train.koopman.dim_galerkin + 1,),
        dtype=jax_env.complex_dtype,
    )
    koopman_eigen = compute_diffusion_regularized_generator_eigen(
        (pars.train.kernel, pars.train.koopman),
        impl_l2,
        kernel,
        train_data,
        kernel_eigen,
        gen_mat,
        out_shardings=shardings.train.koopman_eigen,
    )
    match pars.train.data.time_sampling:
        case "daily":
            growth_scl = 365
            freq_scl = 365
            period_scl = 1
            growth_str = "1/y"
            freq_str = "cycles/year"
            period_str = "days"
        case "monthly":
            growth_scl = 12
            freq_scl = 12
            period_scl = 1 / 12
            growth_str = "1/y"
            freq_str = "cycles/year"
            period_str = "years"
    print(
        tabulate(
            jnp.vstack(
                (
                    koopman_eigen.evals[:NUM_TABULATE].real * growth_scl,
                    koopman_eigen.engys[:NUM_TABULATE],
                    koopman_eigen.efreqs[:NUM_TABULATE]
                    / (2 * jnp.pi)
                    * freq_scl,
                    koopman_eigen.eperiods[:NUM_TABULATE] * period_scl,
                )
            ).T,
            headers=[
                f"Growth rate ({growth_str})",
                "Dirichlet energies",
                f"Eigenfreqs. ({freq_str})",
                f"Eigenperiods ({period_str})",
            ],
            floatfmt=".3f",
            showindex=True,
        )
    )

    # Plot generator spectrum
    if PLOT_MODE is not None and not {"all", "generator_spec"}.isdisjoint(
        WHICH_PLOTS
    ):
        plot_generator_spectrum(
            koopman_eigen,
            frequency_scaling=12 / (2 * np.pi),
            frequency_symbol="$\\nu_j$",
            frequency_units="1/yr",
        )

    # Perform phase alignment of ENSO eigenmodes
    if pars.koopman_mode_family is not None:
        io /= str(pars.koopman_mode_family["enso_all"])
        koopman_eigen, _ = clim.phase_align_koopman_eigen(
            (pars.train.data, pars.train.kernel, pars.train.koopman),
            c_k,
            impl_l2,
            train_data,
            kernel,
            kernel_eigen,
            koopman_eigen,
            which_eigs=pars.koopman_mode_family["enso_all"].idx,
            delay_embedding_alignment=pars.koopman_mode_family[
                "enso_all"
            ].delay_embedding_alignment,
        )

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
            shardings.train.l2.data,
            pars.test.data,
            impl_l2_tst,
            test_data,
            shardings.test.l2.data,
            kernel,
            delay_plot_mode=DELAY_PLOT_MODE,
            plt_date_range=PLT_DATE_RANGE,
            figsize_scaling_factor=1,
            title_formatter=clim.make_koopman_evec_title_formatter(
                pars.koopman_mode_family
            ),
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

    # Compute projections onto Koopman eigenfunctions
    if pars.koopman_projection is not None:
        io /= str(pars.koopman_projection.data)
        io /= str(pars.koopman_projection)
        ds_koopman_proj = compute_koopman_eigen_projections(
            pars.koopman_projection,
            koopman_eigen.dual_evecs(
                kernel_eigen,
                which_kernel_eigs=pars.train.koopman.which_kernel_eigs,
            ),
            weights=1 / pars.train.data.num_delay_samples,
        )

        # Plot representative koopman modes
        if (
            PLOT_MODE is not None
            and not {"all", "koopman_modes"}.isdisjoint(WHICH_PLOTS)
            and KOOPMAN_MODES_PLT is not None
        ):
            _, plot_koopman_mode = make_koopman_mode_plotter(
                ds_koopman_proj,
                vars=pars.koopman_projection.data.varnames,
                # ocean_only_vars=pars.koopman_projection.data.varnames[0],
            )
            if KOOPMAN_MODES_PLT == "interactive":
                while True:
                    i = input(
                        "Select Koopman mode "
                        f"0-{ds_koopman_proj.sizes['mode'] - 1} to plot, "
                        "or press Enter to continue. "
                    )
                    if i == "":
                        break
                    else:
                        try:
                            plot_koopman_mode(int(i))
                        except ValueError:
                            print("Invalid input.")
            else:
                for i in KOOPMAN_MODES_PLT:
                    plot_koopman_mode(i)
                    if "show" in PLOT_MODE:
                        input("Press any key to continue...")

        io -= 2

    # Compute expansion coefficients of the response function
    io /= str(pars.train.koopman_pred)
    io /= str(pars.train.data.response)
    koopman_coeffs = compute_koopman_expansion_coeffs(
        (pars.train.data, pars.train.kernel, pars.train.koopman),
        c_k,
        impl_l2,
        train_data,
        kernel,
        kernel_eigen,
        koopman_eigen,
        pars.train.koopman_pred.which_eigs,
    )

    # Make bar plot of KAF response coefficients
    if PLOT_MODE is not None and not {
        "all",
        "koopman_expansion_coeffs",
    }.isdisjoint(WHICH_PLOTS):
        plot_koopman_expansion_coeffs(
            koopman_coeffs,
            title=("Nino 3.4 index"),
        )

    # Perform time series prediction
    io /= str(pars.test.data)
    koopman_preds = compute_koopman_preds(
        (pars.train.kernel, pars.train.koopman),
        c_k,
        impl_l2,
        train_data,
        kernel,
        kernel_eigen,
        koopman_eigen,
        koopman_coeffs,
        impl_l2_tst,
        test_data,
        num_steps=pars.train.koopman_pred.num_steps,
        dt=1,
        which_eigs=pars.train.koopman_pred.which_eigs,
    ).real

    # Plot running forecast
    if (
        PLOT_MODE is not None
        and not {"all", "koopman_running_pred"}.isdisjoint(WHICH_PLOTS)
        and LEAD_TIMES_PLT is not None
    ):
        _, plot_pred = make_koopman_running_pred_plotter(
            pars.test.data, test_data, koopman_preds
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
                if "show" in PLOT_MODE:
                    input("Press any key to continue...")

    # Compute values of the prediction eigenfunction for training and testing
    # By setting num_after=0 in eig_data_pars, we recoup the
    # num_pred_steps samples that were reserved in pars.train.data.num_after.
    io /= str(pars.train.koopman_kaf_pred)
    io /= str(pars.train.data.covariate)
    eig_data_pars = DataPars(
        covariate=pars.train.data.covariate,
        response=pars.train.data.response,
        num_half_delays=pars.train.data.num_half_delays,
        num_before=pars.train.data.num_before,
        num_after=0,
        velocity_covariate=pars.train.data.velocity_covariate,
        velocity_fd_order=pars.train.data.velocity_fd_order,
    )
    impl_eval_koop = clim.make_data_driven_evaluation_functional(
        data_pars=eig_data_pars,
        dtype=jax_env.real_dtype,
        shardings=shardings.train.l2,
    )
    koop_efun_vals = evaluate_koopman_eigenfunction(
        (pars.train.kernel, pars.train.koopman),
        c_k,
        impl_l2,
        impl_eval_koop,
        kernel,
        pars.train.koopman_kaf_pred.idx_koopman_eig,
        train_data,
        kernel_eigen,
        koopman_eigen,
        train_data,
    )
    io -= 1
    io /= str(pars.test.data.covariate)
    test_eig_data_pars = DataPars(
        covariate=pars.test.data.covariate,
        response=pars.test.data.response,
        num_half_delays=pars.test.data.num_half_delays,
        num_before=pars.test.data.num_before,
        num_after=0,
        velocity_covariate=pars.test.data.velocity_covariate,
        velocity_fd_order=pars.test.data.velocity_fd_order,
    )
    impl_eval_koop_tst = clim.make_data_driven_evaluation_functional(
        data_pars=test_eig_data_pars,
        dtype=jax_env.real_dtype,
        shardings=shardings.test.l2,
    )
    koop_efun_vals_tst = evaluate_koopman_eigenfunction(
        (pars.train.kernel, pars.train.koopman),
        c_k,
        impl_l2,
        impl_eval_koop_tst,
        kernel,
        pars.train.koopman_kaf_pred.idx_koopman_eig,
        train_data,
        kernel_eigen,
        koopman_eigen,
        test_data,
    )
    io -= 1

    # Create KAF training dataset
    kaf_response = jnp.full(
        pars.train.data.num_total_samples,
        jnp.nan + 1j * jnp.nan,
        dtype=jax_env.complex_dtype,
    )
    kaf_response = kaf_response.at[
        pars.train.data.delay_embedding_end : (
            pars.train.data.delay_embedding_end + len(koop_efun_vals)
        )
    ].set(koop_efun_vals)
    kaf_train_data = clim.Data(
        covariate=train_data.covariate, response=kaf_response
    )
    kaf_response_tst = jnp.full(
        pars.test.data.num_total_samples,
        jnp.nan + 1j * jnp.nan,
        dtype=jax_env.complex_dtype,
    )
    kaf_response_tst = kaf_response_tst.at[
        pars.test.data.delay_embedding_end : (
            pars.test.data.delay_embedding_end + len(koop_efun_vals_tst)
        )
    ].set(koop_efun_vals_tst)
    kaf_test_data = clim.Data(
        covariate=test_data.covariate, response=kaf_response_tst
    )

    # Compute expansion coefficients of the prediction eigenfunction
    kaf_coeffs = compute_kaf_expansion_coeffs(
        (pars.train.data, pars.train.kernel),
        impl_l2,
        kaf_train_data,
        kernel,
        kernel_eigen,
        pars.train.koopman_kaf_pred.num_steps,
        pars.train.koopman_kaf_pred.which_kernel_eigs,
    )

    # Make heatmap of KAF response coefficients
    if PLOT_MODE is not None and not {"all", "expansion_coeffs"}.isdisjoint(
        WHICH_PLOTS
    ):
        plot_kaf_expansion_coeffs(
            kaf_coeffs,
            title=(
                "Koopman eigenfunction "
                f"$\\zeta_{{{pars.train.koopman_kaf_pred.idx_koopman_eig}}}$"
            ),
        )

    # Perform time series prediction
    io /= str(pars.test.data)
    kaf_preds = compute_kaf_preds(
        pars.train.kernel,
        impl_l2,
        kaf_train_data,
        kernel,
        kernel_eigen,
        kaf_coeffs,
        impl_l2_tst,
        kaf_test_data,
        pars.train.koopman_kaf_pred.which_kernel_eigs,
    )

    # Plot running forecast
    if (
        PLOT_MODE is not None
        and not {"all", "kaf_running_pred"}.isdisjoint(WHICH_PLOTS)
        and LEAD_TIMES_PLT is not None
    ):
        _, plot_pred = make_kaf_running_pred_plotter(
            pars.test.data,
            kaf_test_data,
            kaf_preds,
            delay_embedding_alignment="end",
            var_label=f"$\\zeta_{{{pars.train.koopman_kaf_pred.idx_koopman_eig}}}$",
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
                if "show" in PLOT_MODE:
                    input("Press any key to continue...")

    # Plot time series forecast
    if (
        PLOT_MODE is not None
        and not {"all", "kaf_pred_timeseries"}.isdisjoint(WHICH_PLOTS)
        and INITIALIZATION_TIMES_PLT is not None
    ):
        _, plot_pred_ts = make_kaf_pred_timeseries_plotter(
            pars.test.data,
            kaf_test_data,
            kaf_preds,
            delay_embedding_alignment="end",
        )
        if INITIALIZATION_TIMES_PLT == "interactive":
            while True:
                i = input(
                    "Select initialization time "
                    f"0-{pars.test.data.num_samples - 1} to plot, "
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
                if "show" in PLOT_MODE:
                    input("Press any key to continue...")

    # Compute forecast skill scores
    skill_scores = compute_skill_scores(
        pars.test.data,
        kaf_test_data,
        kaf_preds,
        dropna=True,
    )
    ts = jnp.arange(pars.test.num_pred_steps + 1)
    match pars.train.data.time_sampling:
        case "daily":
            timestep_str = "days"
        case "monthly":
            timestep_str = "months"
    print(
        tabulate(
            jnp.vstack(
                (ts, skill_scores["nrmses"], skill_scores["accs"].real)
            ).T,
            headers=[
                f"Lead time ({timestep_str})",
                "Normalized RMSE",
                "Anomaly Correlation",
            ],
            floatfmt=".4f",
        )
    )

    # Plot forecast skill scores
    if PLOT_MODE is not None and not {"all", "kaf_skill_scores"}.isdisjoint(
        WHICH_PLOTS
    ):
        plot_forecast_skill_scores(pars.test.data, skill_scores)


if __name__ == "__main__":
    if len(sys.argv) == 2 and (sys.argv[1] == "--help" or sys.argv[1] == "-h"):
        print(__doc__)
    else:
        main()
