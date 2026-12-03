# Python NLSA code

Requires Python 3.13 or above.


## Installation

### Using `venv` and `pip`

Create Python virtual environment:
```shell
python3 -m venv venv
```

Activate virtual environment:
```shell
source ./venv/bin/activate
```

Install `nlsa` module and dependencies by running one of the following command from within the `Python` directory of the NLSA repo. Additional information on install packages can be found in [pyproject.toml](pyproject.toml).  

- CPU installation:
```shell
pip install -e .
```

- NVIDIA GPU installation:
```shell
pip install -e ".[cuda13]"
```

- Additional dependencies for development:
```shell
pip install -e ".[dev]"
```

- Additional dependencies for Xarray:
```shell
pip install -e ".[xarray_complete]"
```

- Install with multiple options:
```shell
pip install -e ".[cuda13, dev, xarray_complete]"
```

## Running the examples

Various numerical examples can be found in the directory `Python/examples`.


## Further info

Deactivate virtual environment:
```shell
deactivate
```

